"""Create and audit a separate source-bound Silver benchmark with local inference."""

import argparse
import json
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher

import numpy as np

from backend.course_demo import folder
from backend.course_text_index import CourseTextIndex, index_folder, read_json
from research.course_rounds import frozen
from research.local_reproduction_client import STRING, object_schema
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.role_pair_study import exclusion_pages


OUT = ROOT / 'research/course_benchmark_expansion'
QUOTAS = {'definition': 25, 'principle': 25, 'comparison': 20, 'cross_chapter': 30, 'numeric_formula': 20}
CAPS = {'requests': 210, 'input_tokens': 1_720_320, 'output_tokens': 270_336}
GENERATION = (
    '你在为NLP课程设计评测题。只依据给出的真实课件片段。输出自足、自然、能脱离这份输入直接提问的中文题干。'
    '不要提到单元、编号、上文、原文或页码。避免复述概念的标题作为完整得分点。'
    '每题给简明答案和必要得分点，每项写实际支持结论的片段编号、独立的事实表述和一段证据与答案中逐字共有的有辨识度的术语。'
    '原理题必须解释过程、机制或原因，比较题明确比较对象和维度，避免隐含的优劣结论。'
    '跨章题必须同时使用不同课件的两个片段。优先让第一步识别出的概念决定第二步要查的事实，保留明确的桥接概念。'
    '纯比较可归跨章，但不算多跳。每项关键事实分别引用对应片段；一段能独立回答就不要写成跨章题。'
    '数值公式题必须基于清晰的原文数字、带单位的量或可辨识的公式解释，不能从 OCR 猜测图形内容。'
    '缺少可靠依据时可少出题或返回空列表。每个指定类别和页的配额见任务。'
)
CRITIC = (
    '你是独立回合的课件题目审核员。只使用题目和列出的片段。逐题验证题干是否自然、自足、无歧义，'
    '答案及每一项得分点是否由对应片段完整支持。仅词项相同不代表支撑。检查题型，比较须有双方，原理须有机制。'
    '多证据题逐个设想去掉一个来源，判断是否会缺失必要事实。跨章是两章互补；真正多跳还需明确第一步所得概念支撑第二步，'
    '并列两章或并列定义不是多跳。数值公式如果符号不清、仅有图或缺条件则拒绝。'
    '把页码、单元、内部编号作为题干条件时拒绝。每题写明具体理由，不接受无据的推断。'
)
NUMERIC = re.compile(r'(?<![\w])(?:\d+\.\d+|\d+\s*[%％]|\d+\s*/\s*\d+)|概率|公式|配分函数|归一化|交叉熵|损失函数|维度')
LEAK = re.compile(r'\b[SPU]\d+(?:[-.]\d+)?\b|(?:上述|以下|该|此|哪一)(?:原文|材料|段落|单元|片段|页面)|课件(?:物理)?第\s*\d+\s*页|\bunit[_ -]?\d', re.I)


def page_key(row):
    return row['document_id'], row.get('page_start', row.get('physical_page'))


def canonical(value):
    return ''.join(re.findall(r'[\w\u4e00-\u9fff]+', value.casefold())).replace('_', '')


def shingles(text):
    text = canonical(text)
    return {text[i:i + 5] for i in range(len(text) - 4)}


def similar(left, right, threshold):
    return bool(left and right) and len(left & right) >= threshold * min(len(left), len(right))


def source_records(parent, groups, all_rows):
    catalog_id = read_json(parent / 'catalog-pointer.json')['id']
    catalog_path = parent / 'catalog' / catalog_id / 'dataset.json'
    catalog = read_json(catalog_path)
    exposed = exclusion_pages()
    exposed.update(page_key(s) for g in groups for s in g['sources'])
    exposed.update(page_key(s) for chapter in read_json(parent / 'chapters.json').values() for s in chapter)
    exposed.update(page_key(s) for case in catalog for s in case['sources'].values())
    for name, field, path in (('role_pair_study', 'source', 'groups.json'),
                              ('full_course_answer', 'reference', 'questions.json')):
        base = ROOT / 'research' / name
        rows = read_json(base / read_json(base / 'pointer.json')['id'] / path)
        exposed.update(page_key(row[field]) for row in rows if row.get(field))
    close = {(doc, page + delta) for doc, page in exposed for delta in (-1, 0, 1)}
    fingerprints = {page_key(row): shingles(row['text']) for row in all_rows}
    blocked = [fingerprints[key] for key in close if key in fingerprints]
    eligible = []
    for row in all_rows:
        key = page_key(row)
        if key in close or not 130 <= len(row['text']) <= 2600 or key[1] < 2:
            continue
        fp = fingerprints[key]
        if len(fp) >= 90 and not any(similar(fp, old, .68) for old in blocked if len(old) >= 90):
            eligible.append(row)
    return eligible, exposed, close, fingerprints, catalog, catalog_path


def snippets(source, prefix):
    text = source['text']
    lines = text.splitlines(keepends=True)
    offsets = np.cumsum([0] + list(map(len, lines))).tolist()
    result = {}
    for i in range(0, len(lines), 3):
        raw = ''.join(lines[i:i + 5])
        excerpt = raw.strip()
        if len(excerpt) < 35:
            continue
        start = offsets[i] + len(raw) - len(raw.lstrip())
        excerpt = excerpt[:420].rstrip()
        result[f'{prefix}-{i + 1}'] = {'text': excerpt, 'start': start, 'end': start + len(excerpt), 'source': prefix}
    return result


def task(scope, kind, sources):
    return {'id': content_hash([scope, kind, [page_key(s) for s in sources]])[:16],
            'scope': scope, 'kind': kind, 'sources': sources}


def pair_tasks(rows, index, fingerprints, scope, maximum, reuse):
    positions = {page_key(row): i for i, row in enumerate(index.sources)}
    offsets = [positions[page_key(row)] for row in rows]
    vecs = index.vectors[offsets]
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vectors = vecs / np.maximum(norms, 1e-12)
    pairs = []
    for i, row in enumerate(rows):
        for j in np.argsort(-(vectors @ vectors[i]))[:30]:
            other = rows[j]
            if j <= i or other['document_id'] == row['document_id']:
                continue
            if similar(fingerprints[page_key(row)], fingerprints[page_key(other)], .45):
                continue
            pairs.append((float(vectors[i] @ vectors[j]), i, int(j)))
    pairs.sort(reverse=True)
    used = Counter()
    document_pairs = Counter()
    selected = []
    for score, i, j in pairs:
        if score < .35 or used[i] >= reuse or used[j] >= reuse:
            continue
        group = tuple(sorted((rows[i]['document_id'], rows[j]['document_id'])))
        if document_pairs[group] >= 4:
            continue
        selected.append(task(scope, 'cross_chapter', [rows[i], rows[j]]))
        document_pairs[group] += 1
        used.update((i, j))
        if len(selected) >= maximum:
            break
    return selected


def prepare():
    parent, original, groups = frozen()
    directory = index_folder(ROOT, original['index'])
    index = CourseTextIndex(directory)
    eligible, exposed, close, fps, catalog, catalog_path = source_records(parent, groups, index.sources)
    pools = defaultdict(list)
    for row in eligible:
        if snippets(row, 'P1'):
            pools[row['document_id']].append(row)
    for rows in pools.values():
        rows.sort(key=lambda row: content_hash(['expansion-2026-11', row['chunk_id']]))
    # Round-robin lectures first, then fill from the remaining eligible pages.
    spread = [rows[i] for i in range(max(map(len, pools.values()))) for rows in pools.values() if i < len(rows)]
    numeric = [row for row in spread if NUMERIC.search(row['text']) and any(char.isdigit() for char in row['text'])]
    numeric = numeric[:44]
    regular = [row for row in spread if row not in numeric][:112]
    tasks = [task('new_course', 'single_page', regular[i:i + 4]) for i in range(0, len(regular), 4)]
    tasks += [task('new_course', 'numeric_formula', numeric[i:i + 3]) for i in range(0, len(numeric), 3)]
    tasks += pair_tasks(spread, index, fps, 'new_course', maximum=43, reuse=2)
    native = folder()
    graph_keys = {page_key(s) for s in read_json(native / 'sources.json')}
    graph_rows = [row for row in index.sources if page_key(row) in graph_keys and snippets(row, 'P1')]
    tasks += pair_tasks(graph_rows, index, fps, 'graph40_diagnostic', maximum=13, reuse=2)
    graph_single = [row for i, row in enumerate(graph_rows) if i % 3 == 1][:12]
    tasks += [task('graph40_diagnostic', 'single_page', graph_single[i:i + 4]) for i in range(0, len(graph_single), 4)]
    if 2 * len(tasks) > CAPS['requests']:
        raise ValueError('Frozen workload exceeds local request cap')
    spec = {'index': index.id, 'ready_sha256': sha256(directory / 'ready.json'),
            'old_catalog': catalog_path.parent.name, 'old_catalog_sha256': sha256(catalog_path),
            'old_questions': [case['question'] for case in catalog], 'graph_index': native.name,
            'graph_pages': sorted(graph_keys), 'explicitly_exposed_pages': sorted(exposed),
            'excluded_with_neighbors': sorted(close), 'near_copy_rule': 'character 5-shingle containment >= 0.68 on excluded pages',
            'pool': {'pages': len(spread), 'documents': len(pools)}, 'tasks_hash': content_hash(tasks),
            'generation_prompt': GENERATION, 'critic_prompt': CRITIC, 'caps': CAPS, 'targets': QUOTAS,
            'model': 'qwen3-4b-q4km', 'temperature': 0, 'seed': 20261106,
            'generation_max_tokens': 1600, 'review_max_tokens': 760,
            'paid_api_requests': 0, 'human_gold': 0,
            'code_sha256': sha256(ROOT / 'research/expand_course_benchmark.py')}
    target = OUT / content_hash(spec)[:24]
    if not (target / 'protocol.json').exists():
        write_json(target / 'protocol.json', {'spec': spec, 'created_at': now()})
        write_json(target / 'tasks.json', tasks)
    write_json(OUT / 'pointer.json', {'id': target.name})
    return target


def load():
    target = OUT / read_json(OUT / 'pointer.json')['id']
    spec = read_json(target / 'protocol.json')['spec']
    tasks = read_json(target / 'tasks.json')
    if content_hash(spec)[:24] != target.name or content_hash(tasks) != spec['tasks_hash']:
        raise ValueError('Frozen input identity differs')
    if sha256(ROOT / 'research/expand_course_benchmark.py') != spec['code_sha256']:
        raise ValueError('Frozen question generation code differs')
    return target, spec, tasks


def point_schema(choices):
    return object_schema({'unit_id': {'type': 'string', 'enum': list(choices)}, 'claim': STRING, 'keyword': STRING})


def model_json(client, path, prompt, payload, schema, max_tokens):
    if not path.exists():
        try:
            raw = client.chat([{'role': 'system', 'content': prompt},
                               {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
                              schema=schema, max_tokens=max_tokens)
            result = {'raw': raw, 'parsed': json.loads(raw)}
        except (ValueError, RuntimeError) as exc:
            result = {'error': f'{type(exc).__name__}: {exc}'}
        write_json(path, result)
    return read_json(path)


def bind(item, choices, sources, kind):
    reasons = []
    q = item['question'].strip()
    answer = item['answer'].strip()
    if LEAK.search(q) or len(q) < 9 or len(q) > 180 or not re.search('[\u4e00-\u9fff]', q):
        reasons.append('question_not_self_contained')
    if not answer or len(answer) > 650:
        reasons.append('invalid_reference_answer')
    points = []
    for point in item['points']:
        unit = choices[point['unit_id']]
        source = sources[unit['source']]
        keyword = canonical(point['keyword'])
        if (len(keyword) < 2 or keyword not in canonical(unit['text'])
                or keyword not in canonical(answer) or not point['claim'].strip()):
            reasons.append('missing_literal_anchor')
        if unit['text'] != source['text'][unit['start']:unit['end']]:
            raise ValueError('Literal quote no longer matches OCR')
        points.append({'source': unit['source'], 'claim': point['claim'], 'keyword': point['keyword'],
                       'quote': unit['text'], 'span': {key: unit[key] for key in ('start', 'end', 'text')}})
    used = list(dict.fromkeys(p['source'] for p in points))
    bound = {key: sources[key] for key in used}
    if kind == 'cross_chapter' and len({s['document_id'] for s in bound.values()}) != 2:
        reasons.append('cross_chapter_evidence_missing')
    if kind != 'cross_chapter' and len(used) != 1:
        reasons.append('unexpected_multiple_pages')
    if kind == 'numeric_formula' and not any(re.search(r'\d', p['keyword']) and re.search(r'\d', p['claim']) for p in points):
        reasons.append('numeric_answer_not_literally_anchored')
    return {**item, 'question': q, 'answer': answer, 'points': points, 'sources': bound, 'reasons': reasons}


def generate(target, spec, current, client):
    sources = {f'P{i + 1}': source for i, source in enumerate(current['sources'])}
    choices = {key: value for prefix, source in sources.items() for key, value in snippets(source, prefix).items()}
    kind = current['kind']
    categories = ['definition', 'principle', 'comparison'] if kind == 'single_page' else [kind]
    schema = object_schema({'questions': {'type': 'array', 'maxItems': 4 if kind == 'single_page' else 2,
        'items': object_schema({'question': STRING, 'answer': STRING, 'type': {'type': 'string', 'enum': categories},
                                'bridge': STRING, 'points': {'type': 'array', 'minItems': 1, 'maxItems': 3,
                                                             'items': point_schema(choices)}})}})
    job = {'single_page': '最多四题，每页最多一题。优先出原理和对照，至少两种题型。找不到可自足的问题可以略过该页。',
           'numeric_formula': '最多两题，每页最多一题。答复必须给出有依据的数值、范围或比例。keyword带数字和相应单位或符号。',
           'cross_chapter': '最多两题，须综合两个不同PDF。第一题优先做桥接。bridge写可在证据中找到的桥接术语，无桥接时写空串。'}
    if not choices:
        return []
    data = model_json(client, target / 'generation' / f"{current['id']}.json", spec['generation_prompt'],
                      {'instruction': job[kind], 'categories': categories, 'sources': {k: s['name'] for k, s in sources.items()},
                       'fragments': {k: v['text'] for k, v in choices.items()}}, schema, spec['generation_max_tokens'])
    if 'error' in data:
        return []
    candidates = []
    for i, item in enumerate(data['parsed']['questions']):
        row = bind(item, choices, sources, kind)
        candidates.append({'id': f"{current['id']}-{i + 1}", 'scope': current['scope'],
                           'label': 'autonomous_silver', 'human_gold': False, **row})
    viable = [row for row in candidates if not row['reasons']]
    if viable:
        verdict = object_schema({'supported': {'type': 'boolean'}, 'clear': {'type': 'boolean'},
            'type_correct': {'type': 'boolean'}, 'both_pages_needed': {'type': 'boolean'},
            'chained_reasoning': {'type': 'boolean'}, 'reason': STRING})
        review = model_json(client, target / 'reviews' / f"{current['id']}.json", spec['critic_prompt'],
            {row['id']: {'question': row['question'], 'answer': row['answer'], 'type': row['type'],
                         'bridge': row['bridge'], 'points': [{k: p[k] for k in ('claim', 'quote', 'source')} for p in row['points']]}
             for row in viable}, object_schema({row['id']: verdict for row in viable}), spec['review_max_tokens'])
        for row in viable:
            audit = review.get('parsed', {}).get(row['id'])
            if not audit:
                row['reasons'].append('review_call_failed')
                continue
            row['review'] = audit
            row['reviewed_at'] = now()
            if not (audit['supported'] and audit['clear'] and audit['type_correct']):
                row['reasons'].append('critic_rejected')
            if kind == 'cross_chapter' and not audit['both_pages_needed']:
                row['reasons'].append('one_page_sufficient')
            bridge = canonical(row['bridge'])
            row['multi_hop_candidate'] = bool(kind == 'cross_chapter' and audit['chained_reasoning'] and len(bridge) >= 2
                and all(any(canonical(p['quote']).find(bridge) >= 0 for p in row['points'] if p['source'] == source)
                        for source in row['sources']))
    return candidates


def finalize(target, spec, tasks):
    previous = [canonical(q) for q in spec['old_questions']]
    seen = defaultdict(list)
    used_single_pages = defaultdict(set)
    retained = []
    selected = defaultdict(list)
    for current in tasks:
        path = target / 'candidates' / f"{current['id']}.json"
        if not path.exists():
            continue
        for row in read_json(path):
            key = canonical(row['question'])
            scope = row['scope']
            if not row['reasons']:
                candidates = previous + seen[scope]
                if any(key == q or (abs(len(key) - len(q)) <= 12 and SequenceMatcher(None, key, q).ratio() >= .87)
                       for q in candidates):
                    row['reasons'].append('duplicate_or_near_duplicate_question')
            if not row['reasons']:
                bucket = row['type']
                pages = {page_key(s) for s in row['sources'].values()}
                if scope == 'new_course' and bucket != 'cross_chapter' and pages & used_single_pages[scope]:
                    row['reasons'].append('single_page_already_represented')
                elif scope == 'new_course' and len(selected[bucket]) >= spec['targets'][bucket]:
                    row['reasons'].append('held_in_reserve_above_quota')
                elif bucket == 'cross_chapter' and any(
                    pages == {page_key(s) for s in case['sources'].values()} for case in selected[scope + ':pairs']
                ):
                    row['reasons'].append('source_pair_already_represented')
                else:
                    seen[scope].append(key)
                    if bucket == 'cross_chapter':
                        selected[scope + ':pairs'].append(row)
                    else:
                        used_single_pages[scope].update(pages)
                    selected[bucket if scope == 'new_course' else scope].append(row)
            row['eligible'] = not row['reasons']
            row['review_status'] = 'autonomous_approved' if row['eligible'] else 'not_selected'
            retained.append(row)
    primary = [row for row in retained if row['eligible'] and row['scope'] == 'new_course']
    graph = [row for row in retained if row['eligible'] and row['scope'] == 'graph40_diagnostic']
    for row in graph:
        if not {page_key(s) for s in row['sources'].values()} <= {tuple(k) for k in spec['graph_pages']}:
            raise ValueError('Graph diagnostic escaped frozen graph coverage')
    for row in primary:
        if {page_key(s) for s in row['sources'].values()} & {tuple(k) for k in spec['excluded_with_neighbors']}:
            raise ValueError('New confirmation source overlaps old evidence')
    write_json(target / 'all-candidates.json', retained)
    write_json(target / 'course-questions.json', primary)
    write_json(target / 'graph40-questions.json', graph)
    status = {'tasks_done': sum((target / 'candidates' / f"{t['id']}.json").exists() for t in tasks),
              'tasks_total': len(tasks), 'candidates': len(retained), 'course': len(primary), 'graph40': len(graph),
              'types': dict(Counter(r['type'] for r in primary)), 'graph_types': dict(Counter(r['type'] for r in graph)),
              'new_page_count': len({page_key(s) for row in primary for s in row['sources'].values()}),
              'new_document_count': len({s['document_id'] for row in primary for s in row['sources'].values()}),
              'course_multi_hop_candidates': sum(bool(row.get('multi_hop_candidate')) for row in primary),
              'graph_multi_hop_candidates': sum(bool(row.get('multi_hop_candidate')) for row in graph),
              'reasons': dict(Counter(reason for row in retained for reason in row['reasons'])),
              'human_gold': 0, 'paid_api_requests': 0, 'updated_at': now()}
    if status['tasks_done'] == len(tasks):
        status['course_sha256'] = sha256(target / 'course-questions.json')
        status['graph40_sha256'] = sha256(target / 'graph40-questions.json')
        status['dataset_version'] = content_hash([status['course_sha256'], status['graph40_sha256']])[:24]
    write_json(target / 'status.json', status)
    return status


def run():
    target, spec, tasks = load()
    client = LocalModelSession(target / 'inference', caps=spec['caps'])
    for i, current in enumerate(tasks):
        path = target / 'candidates' / f"{current['id']}.json"
        if not path.exists():
            write_json(path, generate(target, spec, current, client))
        if i % 5 == 4 or i == len(tasks) - 1:
            status = finalize(target, spec, tasks)
            print(json.dumps({**status, 'usage': client.stats()}, ensure_ascii=False), flush=True)
    write_json(target / 'usage.json', client.stats())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run', 'summarize'))
    args = parser.parse_args()
    if args.command == 'prepare':
        print(prepare())
    elif args.command == 'run':
        run()
    else:
        print(json.dumps(finalize(*load()), ensure_ascii=False))
