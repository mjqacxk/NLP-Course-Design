"""Full-course, source-bound concept graph builder with persistent model receipts."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path
import re
import time

import networkx as nx
import tiktoken

from backend.atomic_io import write_json
from backend.course_ontology import CHAPTERS, PREDICATES, vocabulary
from backend.course_reader import CourseReaderSession
from backend.course_text_index import CourseTextIndex, index_folder, read_json
from backend.parsing import digest
from backend.runtime_client import RuntimeModelSession
from backend.source_focus import locate_excerpt, normalized_positions, text_hash
from backend.source_state import valid_sources
from backend.store import Store, now
from research.local_reproduction_client import object_schema
from research.paper_protocol import content_hash

VERSION = 'full-course-concept-graph-v1'
CAPS = {'requests': 800, 'input_tokens': 6_553_600, 'output_tokens': 1_228_800}
EXTRACT_SYSTEM = (
    '从NLP课件中抽取明确的知识关系。只使用提供的实体ID、关系类型和原文行号。'
    '每条关系必须由同一页的一段连续原文明示，subject和object都必须在该段出现。'
    'start/end是原文行号，包含首尾，最多20行。不要把同页出现视为语义关系。'
    '不要根据常识补充，不从问句、练习题或目录推断事实。关系方向必须准确。'
    'is_a=A属于B；part_of=A是B的组成部分；uses=A使用B；used_for=A用于任务B；'
    'predicts=A预测B；outputs=A输出B；takes_input=A接收B作为输入；mitigates=A缓解B；'
    'contrasts_with=原文对比A和B；represents=A表示B；evaluated_by=A用指标B评价；'
    'trained_by=A用方法B训练；extends=A扩展自B；stores=A存储B；requires=A依赖B。'
    '候选记忆和细胞状态不是LSTM的额外门；不要把缓解问题改成保证解决问题。'
    'JSON每个P编号对应该页的关系数组。逐页处理，只能用该页列出的实体ID。'
    '每页最多三条最重要的明示关系；无直接关系则该页返回空数组。'
)
CHECK_SYSTEM = (
    '你是NLP课程图谱审校员。逐条核对指定关系是否由quote直接支持，包括主客体、关系类型和方向。'
    '只根据quote，不用外部常识补足缺失信息。仅同页出现、目录列举、问句或表达含糊不算支持。'
    '属于关系与组成关系不同；候选状态不是LSTM的门；比较不表示因果；用于与使用的方向不同。'
    'supported=原文支持整个关系；unsupported=原文矛盾或方向错误；uncertain=缺乏直接依据。'
    '对每个关系ID给且仅给一个判定，不遗漏，不新增ID。'
)


def chapter_number(name):
    match = re.match(r'lec(\d+)\s', name, re.I)
    if not match or int(match[1]) not in CHAPTERS:
        raise ValueError('无法识别课件讲次：' + name)
    return int(match[1])


def page_kind(source):
    title = source.get('title', '').strip()
    if source['page_start'] == 1:
        return 'cover'
    if re.match(r'^(?:Thanks|Thank you|bilibili)\b', title, re.I):
        return 'closing'
    if re.search(r'课程信息|课程实施|课程目标|教材和参考|课程考核', title):
        return 'administration'
    if re.match(r'^(?:本讲目录|目录)$', title):
        return 'contents'
    if re.search(r'主观题|思考互动|面试题|给定下列', title):
        return 'exercise'
    return 'teaching'


@lru_cache(maxsize=4096)
def alias_pattern(alias):
    needle = normalized_positions(alias)[0]
    return needle, re.compile(re.escape(needle))


def match_vocabulary(text, entries, *, allow_compound_ocr=False):
    flattened, positions = normalized_positions(text)
    matched = {}
    for entry in entries:
        if entry['id'] in ('entity', 'relation', 'attribute') and not re.search(
                r'知识图谱|Knowledge\s*Graph|RDF|三元组|关系抽取|实体识别|实体链接|本体', text, re.I):
            continue
        if entry['id'] == 'classification' and not re.search(
                r'分类任务|文本分类|分类器|情感分类|classification|Naive\s*Bayes', text, re.I):
            continue
        spans = []
        for alias in entry['aliases']:
            needle, pattern = alias_pattern(alias)
            if not needle:
                continue
            for match in pattern.finditer(flattened):
                a, b = match.span()
                start, end = positions[a], positions[b - 1] + 1
                # Whitespace inside an alias is flexible, but word boundaries belong
                # to the original text; normalization must not join adjacent words.
                compound = allow_compound_ocr and len(needle) >= 10 and bool(re.search(r'\s', alias))
                if not compound and needle[0].isascii() and needle[0].isalnum() and start and text[start - 1].isascii() and text[start - 1].isalnum():
                    continue
                if not compound and needle[-1].isascii() and needle[-1].isalnum() and end < len(text) and text[end].isascii() and text[end].isalnum():
                    continue
                spans.append({'start': start, 'end': end, 'surface': text[start:end], 'alias': alias})
        if spans:
            unique = {(s['start'], s['end']): s for s in spans}
            matched[entry['id']] = sorted(unique.values(), key=lambda s: (s['start'], -(s['end'] - s['start'])))
    return matched


def source_excerpt(text, span):
    a = text.rfind('\n', 0, span['start']) + 1
    b = text.find('\n', span['end'])
    b = len(text) if b < 0 else b
    # A title alone is a locator, not an explanatory definition.
    if b - a < 20:
        next_end = text.find('\n', b + 1)
        b = min(len(text), b + 160) if next_end < 0 else next_end
    quote = text[a:b].strip()
    located = locate_excerpt(text, quote)
    if located:
        return {'start': located['start'], 'end': located['end']}
    return {'start': max(0, span['start'] - 70), 'end': min(len(text), span['end'] + 100)}


def dedup_text(text):
    text = re.sub(r'(?im)^\s*page\s*\d+\s*$', '', text)
    return normalized_positions(text)[0]


def prepare(root):
    store = Store(root / 'data')
    text_id = read_json(root / 'data/course_text/active.json')['id']
    index = CourseTextIndex(index_folder(root, text_id))
    sources = valid_sources(store, index.sources, strict=True)
    documents = store.rows("SELECT * FROM documents WHERE removed=0 AND status='parsed' ORDER BY name")
    documents = [d for d in documents if re.match(r'lec\d+\s', d['name'], re.I)]
    if {chapter_number(d['name']) for d in documents} != set(CHAPTERS) or len(documents) != 12:
        raise ValueError('全课程构建需要当前12讲的完整课件。')
    expected = {d['id']: d['sha256'] for d in documents}
    if {s['document_id'] for s in sources} != set(expected):
        raise ValueError('全课文本索引与当前课程文档范围不一致。')
    entries = vocabulary()
    by_id = {e['id']: e for e in entries}
    matches, page_rows, groups = {}, [], {}
    for source in sorted(sources, key=lambda s: (chapter_number(s['name']), s['page_start'])):
        key = source['chunk_id']
        kind = page_kind(source)
        found = match_vocabulary(source['text'], entries) if kind not in ('cover', 'closing', 'administration') else {}
        matches[key] = found
        page_rows.append({'key': key, 'document_id': source['document_id'], 'page': source['page_start'],
                          'chapter': chapter_number(source['name']), 'kind': kind, 'concept_ids': sorted(found),
                          'ocr_sha256': text_hash(source['text'])})
        if kind == 'teaching' and len(found) >= 2:
            fingerprint = content_hash(dedup_text(source['text']))
            groups.setdefault(fingerprint, []).append(source)
    physical = []
    indexed = {(s['document_id'], s['page_start']) for s in sources}
    for doc in sorted(documents, key=lambda d: chapter_number(d['name'])):
        for row in store.pages(doc['id']):
            key = (doc['id'], row['page'])
            physical.append({'document_id': doc['id'], 'chapter': chapter_number(doc['name']), 'page': row['page'],
                             'state': 'text_indexed' if key in indexed else 'no_usable_text'})
        if len(store.pages(doc['id'])) != doc['page_count']:
            raise ValueError('课件物理页目录不完整。')
    spec = {'version': VERSION, 'text_index_id': text_id, 'sources_sha256': content_hash(sources),
            'ontology_sha256': content_hash(entries), 'documents': expected,
            'extraction_model': 'qwen3-4b-q4km', 'review_model': 'qwen25-3b-instruct-q4km',
            'caps_per_model': CAPS, 'external_calls': 0}
    target = root / 'data/course_graph/builds' / content_hash(spec)[:24]
    target.mkdir(parents=True, exist_ok=True)
    write_json(target / 'spec.json', spec)
    write_json(target / 'pages.json', {'text_pages': page_rows, 'physical_pages': physical})
    write_json(target / 'sources.json', sources)
    source_map = {s['chunk_id']: s for s in sources}
    # Batches contain complete pages and are independent, so interrupted builds resume.
    encoder = tiktoken.get_encoding('cl100k_base')
    batches, batch = [], []
    for rows in groups.values():
        source = rows[0]
        if batch and (len(batch) >= 6 or len(encoder.encode('\n'.join(s['text'] for s in batch + [source]))) > 2800):
            batches.append(batch)
            batch = []
        batch.append(source)
    if batch:
        batches.append(batch)
    write_json(target / 'build-plan.json', {'at': now(), 'source_pages': len(sources), 'physical_pages': len(physical),
        'vocabulary_entries': len(entries), 'found_concepts': len({k for v in matches.values() for k in v}),
        'page_kinds': dict(Counter(r['kind'] for r in page_rows)), 'unique_relation_pages': len(groups),
        'extraction_batches': len(batches), 'duplicate_groups': {k: [s['chunk_id'] for s in v] for k, v in groups.items()}})
    return store, target, spec, sources, by_id, matches, batches, groups, source_map


def bind_relation(row, page_map, matches, by_id):
    subject, obj, predicate = row['subject'], row['object'], row['predicate']
    source = page_map.get(row['page'])
    if not source or subject == obj or subject not in by_id or obj not in by_id or predicate not in PREDICATES:
        return None, 'invalid_entity_or_relation'
    found = matches[source['chunk_id']]
    if subject not in found or obj not in found:
        return None, 'endpoint_not_present_on_page'
    lines = source['text'].splitlines(keepends=True)
    a, b = row['start'], row['end']
    if not 1 <= a <= b <= len(lines) or b - a >= 20:
        return None, 'invalid_line_range'
    quote = ''.join(lines[a - 1:b]).strip()
    quote = re.sub(r'\n\s*Page\s*\d+\s*$', '', quote, flags=re.I).strip()
    span = locate_excerpt(source['text'], quote)
    if span is None:
        # Locate a short repeated phrase using the model's explicit line range.
        offset = sum(len(line) for line in lines[:a - 1])
        part = ''.join(lines[a - 1:b])
        local = part.find(quote)
        if local >= 0:
            span = {'start': offset + local, 'end': offset + local + len(quote), 'text': quote}
    if span is None:
        return None, 'excerpt_not_bound'
    for ident in (subject, obj):
        if not any(span['start'] <= s['start'] and s['end'] <= span['end'] for s in found[ident]):
            # Recover the surrounding title/context as an original continuous span.
            nearest = min(found[ident], key=lambda s: max(span['start'] - s['end'], s['start'] - span['end'], 0))
            start = min(span['start'], nearest['start'])
            end = max(span['end'], nearest['end'])
            start = source['text'].rfind('\n', 0, start) + 1
            newline = source['text'].find('\n', end)
            end = len(source['text']) if newline < 0 else newline
            span = {'start': start, 'end': end, 'text': source['text'][start:end]}
    if not 12 <= len(span['text']) <= 1800:
        return None, 'excerpt_too_short_or_broad'
    if predicate == 'contrasts_with' and subject > obj:
        subject, obj = obj, subject
    evidence = {'page_key': source['chunk_id'], 'start': span['start'], 'end': span['end'], 'quote': span['text']}
    result = {'subject': subject, 'predicate': predicate, 'object': obj, 'evidence': evidence}
    result['id'] = content_hash(result)[:20]
    return result, None


def extraction_payload(batch, matches, by_id):
    ids = sorted({key for source in batch for key in matches[source['chunk_id']]})
    pages = {f'P{i}': source for i, source in enumerate(batch, 1)}
    payload = {'entities': [{'id': key, 'label': by_id[key]['label']} for key in ids],
               'pages': [{'id': key, 'concepts_present': sorted(matches[source['chunk_id']]),
                          'lines': {str(i): line for i, line in enumerate(source['text'].splitlines(), 1)}}
                         for key, source in pages.items()]}
    schema = object_schema({key: {'type': 'array', 'maxItems': 3, 'items': object_schema({
        'subject': {'type': 'string', 'enum': sorted(matches[source['chunk_id']])},
        'predicate': {'type': 'string', 'enum': list(PREDICATES)},
        'object': {'type': 'string', 'enum': sorted(matches[source['chunk_id']])},
        'start': {'type': 'integer', 'minimum': 1}, 'end': {'type': 'integer', 'minimum': 1},
    })} for key, source in pages.items()})
    return payload, schema, pages


def extract_all(target, matches, by_id, batches, limit=None):
    client = RuntimeModelSession(target / 'extraction', caps=CAPS)
    accepted, rejected = [], []
    began = time.perf_counter()
    for i, batch in enumerate(batches[:limit] if limit else batches):
        payload, schema, pages = extraction_payload(batch, matches, by_id)
        messages = [{'role': 'system', 'content': EXTRACT_SYSTEM},
                    {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
        fingerprint = content_hash([messages, schema])
        path = target / 'raw-extraction' / (fingerprint + '.json')
        if path.exists():
            record = read_json(path)
        else:
            raw = client.chat(messages, schema=schema, max_tokens=2304)
            record = {'request_sha256': fingerprint, 'response': json.loads(raw), 'at': now()}
            write_json(path, record)
        for page_key, page_relations in record['response'].items():
            for row in page_relations:
                row = {**row, 'page': page_key}
                bound, reason = bind_relation(row, pages, matches, by_id)
                if bound:
                    accepted.append(bound)
                else:
                    rejected.append({'candidate': row, 'reason': reason, 'batch': i})
        progress = {'phase': 'extraction', 'completed': i + 1, 'total': len(batches),
                    'bound_candidates': len(accepted), 'rejected_bindings': len(rejected),
                    'seconds': time.perf_counter() - began, 'usage': client.stats(), 'at': now()}
        write_json(target / 'progress.json', progress)
        print(json.dumps({k: progress[k] for k in ('phase', 'completed', 'total', 'bound_candidates', 'rejected_bindings')}) , flush=True)
    unique = {r['id']: r for r in accepted}
    write_json(target / 'bound-candidates.json', list(unique.values()))
    write_json(target / 'rejected-bindings.json', rejected)
    if not limit or limit >= len(batches):
        write_json(target / 'extraction-completion.json', {'batches': len(batches), 'at': now(),
            'candidates_sha256': digest(target / 'bound-candidates.json')})
    return list(unique.values())


def review_all(target, candidates, by_id):
    client = CourseReaderSession(target / 'review', caps=CAPS)
    # Equivalent triples are reviewed once per original supporting excerpt.
    encoder = tiktoken.get_encoding('cl100k_base')
    batches, batch = [], []
    for candidate in candidates:
        row = {'id': candidate['id'], 'subject': by_id[candidate['subject']]['label'],
               'predicate': PREDICATES[candidate['predicate']], 'object': by_id[candidate['object']]['label'],
               'quote': candidate['evidence']['quote']}
        if batch and (len(batch) >= 14 or len(encoder.encode(json.dumps(batch + [row], ensure_ascii=False))) > 3300):
            batches.append(batch)
            batch = []
        batch.append(row)
    if batch:
        batches.append(batch)
    decisions = {}
    for i, batch in enumerate(batches):
        ids = [r['id'] for r in batch]
        schema = object_schema({'verdicts': {'type': 'array', 'maxItems': len(batch), 'items': object_schema({
            'id': {'type': 'string', 'enum': ids},
            'verdict': {'type': 'string', 'enum': ['supported', 'unsupported', 'uncertain']},
        })}})
        messages = [{'role': 'system', 'content': CHECK_SYSTEM},
                    {'role': 'user', 'content': json.dumps({'relations': batch}, ensure_ascii=False)}]
        fingerprint = content_hash([messages, schema])
        path = target / 'raw-review' / (fingerprint + '.json')
        if path.exists():
            parsed = read_json(path)['response']
        else:
            raw = client.chat(messages, schema=schema, max_tokens=1024)
            parsed = json.loads(raw)
            write_json(path, {'request_sha256': fingerprint, 'response': parsed, 'at': now()})
        counts = Counter(r['id'] for r in parsed['verdicts'])
        for ident in ids:
            verdict = next((r['verdict'] for r in parsed['verdicts'] if r['id'] == ident), 'uncertain')
            decisions[ident] = verdict if counts[ident] == 1 else 'uncertain'
        write_json(target / 'review-decisions.json', decisions)
        write_json(target / 'progress.json', {'phase': 'review', 'completed': i + 1, 'total': len(batches),
            'decisions': dict(Counter(decisions.values())), 'usage': client.stats(), 'at': now()})
        print(json.dumps({'phase': 'review', 'completed': i + 1, 'total': len(batches),
                          'decisions': dict(Counter(decisions.values()))}), flush=True)
    write_json(target / 'review-completion.json', {'batches': len(batches), 'at': now(),
        'candidates_sha256': digest(target / 'bound-candidates.json'),
        'decisions_sha256': digest(target / 'review-decisions.json')})
    return decisions


def assemble(root, target, spec, sources, by_id, matches, candidates, decisions, groups):
    pages = read_json(target / 'pages.json')
    source_map = {s['chunk_id']: s for s in sources}
    entity_refs, observed = defaultdict(list), defaultdict(set)
    for page_key, found in matches.items():
        source = source_map[page_key]
        for ident, spans in found.items():
            best = max(spans, key=lambda s: s['end'] - s['start'])
            region = source_excerpt(source['text'], best)
            entity_refs[ident].append({'page_key': page_key, **region})
            observed[ident].update(s['surface'] for s in spans)
    nodes = []
    for ident in sorted(entity_refs):
        entry = by_id[ident]
        refs = entity_refs[ident]
        chapter_ids = sorted({chapter_number(source_map[r['page_key']]['name']) for r in refs})
        nodes.append({'id': ident, 'label': entry['label'], 'type': entry['type'],
                      'aliases': entry['aliases'], 'observed_forms': sorted(observed[ident]),
                      'chapter_ids': chapter_ids, 'evidence': refs, 'kind': 'concept',
                      'review_status': 'source_verified'})
    entities = {n['id']: n for n in nodes}
    # Semantic relationships are kept separate from course/lecture membership.
    relations = {}
    duplicates = {source['chunk_id']: rows for rows in groups.values() for source in rows}
    audit = []
    for candidate in candidates:
        verdict = decisions.get(candidate['id'], 'uncertain')
        audit.append({'id': candidate['id'], 'verdict': verdict,
                      'disposition': 'published' if verdict == 'supported' else 'excluded'})
        if verdict != 'supported':
            continue
        subject, obj, predicate = candidate['subject'], candidate['object'], candidate['predicate']
        ident = content_hash([subject, predicate, obj])[:20]
        edge = relations.setdefault(ident, {'id': ident, 'source': subject, 'target': obj,
            'predicate': predicate, 'label': PREDICATES[predicate], 'kind': 'semantic',
            'review_status': 'model_cross_checked', 'evidence': []})
        evidence = candidate['evidence']
        for source in duplicates.get(evidence['page_key'], [source_map[evidence['page_key']]]):
            located = locate_excerpt(source['text'], evidence['quote'])
            if located:
                ref = {'page_key': source['chunk_id'], 'start': located['start'], 'end': located['end']}
                if ref not in edge['evidence']:
                    edge['evidence'].append(ref)
    edges = list(relations.values())
    documents = []
    for chapter in CHAPTERS:
        chapter_sources = [s for s in sources if chapter_number(s['name']) == chapter]
        physical_pages = [p for p in pages['physical_pages'] if p['chapter'] == chapter]
        document = chapter_sources[0]
        documents.append({'chapter': chapter, 'id': document['document_id'], 'name': document['name'],
            'sha256': document['document_sha256'], 'title': CHAPTERS[chapter], 'physical_pages': len(physical_pages),
            'text_pages': len(chapter_sources), 'concepts': sum(chapter in n['chapter_ids'] for n in nodes),
            'relation_count': sum(any(chapter_number(source_map[r['page_key']]['name']) == chapter
                                      for r in e['evidence']) for e in edges)})
    semantic = nx.Graph()
    semantic.add_nodes_from(entities)
    semantic.add_edges_from((e['source'], e['target']) for e in edges)
    graph = {'version': VERSION, 'spec': spec, 'nodes': nodes, 'edges': edges, 'chapters': documents,
             'metrics': {'documents': len(documents), 'physical_pages': len(pages['physical_pages']),
                'scanned_text_pages': len(sources), 'concepts': len(nodes), 'semantic_relations': len(edges),
                'membership_relations': sum(len(n['chapter_ids']) for n in nodes),
                'pages_with_concepts': sum(bool(p['concept_ids']) for p in pages['text_pages']),
                'pages_with_semantic_evidence': len({r['page_key'] for e in edges for r in e['evidence']}),
                'cross_chapter_concepts': sum(len(n['chapter_ids']) > 1 for n in nodes),
                'semantic_isolates': len(list(nx.isolates(semantic))),
                'semantic_components': nx.number_connected_components(semantic),
                'semantic_largest_component': max((len(c) for c in nx.connected_components(semantic)), default=0),
                'relation_types': dict(Counter(e['predicate'] for e in edges)),
                'page_kinds': dict(Counter(p['kind'] for p in pages['text_pages']))},
             'review': {'automatic': True, 'method': 'canonical_alias_and_original_span_then_cross_model_review',
                       'candidate_verdicts': dict(Counter(decisions.values())), 'human_gold': False}}
    write_json(target / 'candidate-audit.json', audit)
    write_json(target / 'graph.json', graph)
    write_json(target / 'build-usage.json', {
        'extraction': RuntimeModelSession(target / 'extraction', caps=CAPS).stats(),
        'review': CourseReaderSession(target / 'review', caps=CAPS).stats(), 'paid_api_requests': 0})
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('prepare', 'extract', 'review', 'assemble', 'all'), default='all')
    parser.add_argument('--limit-batches', type=int)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    store, target, spec, sources, by_id, matches, batches, groups, _ = prepare(root)
    print('WORKSPACE', target, flush=True)
    if args.stage == 'prepare':
        print(json.dumps(read_json(target / 'build-plan.json'), ensure_ascii=False, default=str)[:1400])
        return
    if args.stage in ('extract', 'all'):
        candidates = extract_all(target, matches, by_id, batches, args.limit_batches)
    else:
        candidates = read_json(target / 'bound-candidates.json')
    if args.limit_batches:
        print('Bounded extraction probe complete; no publication.', flush=True)
        return
    if args.stage in ('review', 'all'):
        decisions = review_all(target, candidates, by_id)
    else:
        decisions = read_json(target / 'review-decisions.json') if (target / 'review-decisions.json').exists() else {}
    if args.stage in ('assemble', 'all'):
        valid_sources(store, sources, strict=True)
        graph = assemble(root, target, spec, sources, by_id, matches, candidates, decisions, groups)
        print(json.dumps(graph['metrics'], ensure_ascii=False), flush=True)
        write_json(target / 'progress.json', {'phase': 'assembled', 'metrics': graph['metrics'], 'at': now()})


if __name__ == '__main__':
    main()
