"""Validate, export and atomically publish a complete course graph release."""
import argparse
from collections import Counter
import copy
import csv
import json
from pathlib import Path
import re
import zipfile

import networkx as nx

from backend.atomic_io import write_json
from backend.course_graph_build import chapter_number, match_vocabulary, page_kind, source_excerpt
from backend.course_ontology import CHAPTERS, PREDICATES, vocabulary
from backend.course_text_index import read_json
from backend.parsing import digest
from backend.source_state import valid_sources
from backend.store import Store, now
from research.paper_protocol import content_hash

LEXICAL_CUES = {
    'is_a': r'是|属于|分为|包括|包含|\bis\b|\bare\b|type|kind|include',
    'part_of': r'包括|包含|组成|构成|部分|模块|\bpart\b|component|block|gate|encoder|decoder',
    'uses': r'采用|使用|利用|通过|结合|依靠|引入|\buse|using|\bwith\b|based|employ',
    'used_for': r'用于|用来|应用|任务|\btask|\bfor\b|application',
    'predicts': r'预测|predict', 'outputs': r'输出|生成|得到|\boutput|produce|return',
    'takes_input': r'输入|接收|\binput|receive',
    'mitigates': r'缓解|减轻|解决|避免|mitigat|alleviat|reduc|prevent',
    'contrasts_with': r'对比|比较|区别|相比|\bvs\b|versus|whereas|contrast',
    'represents': r'表示|表征|编码|represent|encoding',
    'trained_by': r'训练|学习|反向传播|train|learning|gradient|优化',
    'extends': r'扩展|演变|改进|变体|extend|variant|基于|based',
    'stores': r'存储|store|storage|数据库|表',
    'requires': r'需要|依赖|要求|require|depend|假设|assumption',
}
PROBLEMS = {'sparsity', 'vanishing', 'exploding', 'long-dependency', 'oov', 'overfitting',
            'ambiguity', 'hallucination', 'label-bias'}
EDITORIAL_PREDICATES = {'studies': '研究对象', 'has_property': '具有特征',
                        'has_task': '包含任务', 'has_application': '应用任务',
                        'retains': '保留', 'faces_problem': '面临问题',
                        'controls_write': '控制写入', 'controls_output': '控制输出',
                        'followed_by': '后续阶段', 'models_factor': '刻画因素',
                        'intersects_with': '交叉领域', 'has_stage': '包含阶段'}


def apply_editorial_vocabulary(graph, sources, corrections, base_vocabulary=None):
    """Rebuild mentions after explicit terminology adjudication; never add absent terms."""
    entries = {row['id']: copy.deepcopy(row) for row in (vocabulary() if base_vocabulary is None else base_vocabulary)}
    for update in corrections.get('vocabulary_updates', []):
        if update['id'] in entries:
            if update.get('label'):
                entries[update['id']]['label'] = update['label']
            if update.get('normalization_note'):
                entries[update['id']]['normalization_note'] = update['normalization_note']
            if update.get('replace_aliases'):
                entries[update['id']]['aliases'] = update['replace_aliases']
            entries[update['id']]['aliases'] = list(dict.fromkeys(
                entries[update['id']]['aliases'] + update.get('aliases', [])))
        else:
            entries[update['id']] = {k: update[k] for k in ('id', 'label', 'type', 'aliases')}
    mentions, observed, page_matches = {}, {}, {}
    for key, source in sources.items():
        if page_kind(source) in ('cover', 'closing', 'administration'):
            found = {}
        else:
            found = match_vocabulary(source['text'], list(entries.values()), allow_compound_ocr=True)
            for ident in ('query', 'key', 'value'):
                if ident in found and not re.search(r'Attention|注意力|查询向量|键向量|值向量', source['text'], re.I):
                    del found[ident]
            if 'natural-language' in found:
                # "natural language processing" is a field name, not an independent
                # mention that makes that field a subtype of natural language.
                found['natural-language'] = [s for s in found['natural-language']
                    if not re.match(r'处理|\s*Processing', source['text'][s['end']:], re.I)]
                if not found['natural-language']:
                    del found['natural-language']
            if 'oov' in found:
                found['oov'] = [s for s in found['oov'] if source['text'][max(0, s['start'] - 1):s['start']] not in ('派', '衍')]
                if not found['oov']:
                    del found['oov']
        page_matches[key] = sorted(found)
        for ident, spans in found.items():
            best = max(spans, key=lambda s: s['end'] - s['start'])
            mentions.setdefault(ident, []).append({'page_key': key, **source_excerpt(source['text'], best)})
            observed.setdefault(ident, set()).update(s['surface'] for s in spans)
    graph['nodes'] = [{**entries[key], 'chapter_ids': sorted({chapter_number(sources[r['page_key']]['name']) for r in refs}),
        'evidence': refs, 'observed_forms': sorted(observed[key]), 'kind': 'concept', 'review_status': 'source_verified'}
        for key, refs in sorted(mentions.items())]
    graph['vocabulary'] = list(entries.values())
    graph['spec']['release_vocabulary_sha256'] = content_hash(graph['vocabulary'])
    graph['spec']['release_match_policy'] = 'original_word_boundaries_and_long_multiword_ocr_v2'
    graph['metrics'].update(concepts=len(graph['nodes']), pages_with_concepts=sum(bool(v) for v in page_matches.values()),
        cross_chapter_concepts=sum(len(n['chapter_ids']) > 1 for n in graph['nodes']))
    for chapter in graph['chapters']:
        chapter['concepts'] = sum(chapter['chapter'] in n['chapter_ids'] for n in graph['nodes'])
    return page_matches


def predicate_gate(edge, quote, entries):
    """A conservative language/type filter supplements model review; it is not a proof."""
    predicate = edge['predicate']
    source, target = entries[edge['source']], entries[edge['target']]
    if predicate == 'evaluated_by':
        return target['type'] == 'metric'
    if predicate == 'mitigates' and edge['target'] not in PROBLEMS:
        return False
    if predicate == 'trained_by' and target['type'] not in ('method', 'algorithm'):
        return False
    if predicate == 'extends' and source['type'] != target['type']:
        return False
    if not re.search(LEXICAL_CUES.get(predicate, r'(?!)'), quote, re.I):
        return False
    # An observed, frequent extraction error is model->corpus "represents" merely
    # because a benchmark's English name contains Corpus.
    if predicate == 'represents' and source['type'] == 'model' and target['type'] == 'data':
        return False
    return True


def refresh_metrics(graph, sources):
    network = nx.Graph()
    network.add_nodes_from(n['id'] for n in graph['nodes'])
    network.add_edges_from((e['source'], e['target']) for e in graph['edges'])
    graph['metrics'].update(semantic_relations=len(graph['edges']),
        chapter_membership_relations=sum(len(n['chapter_ids']) for n in graph['nodes']),
        course_hierarchy_relations=len(graph['chapters']),
        membership_relations=sum(len(n['chapter_ids']) for n in graph['nodes']) + len(graph['chapters']),
        pages_with_semantic_evidence=len({r['page_key'] for e in graph['edges'] for r in e['evidence']}),
        semantic_isolates=len(list(nx.isolates(network))), semantic_components=nx.number_connected_components(network),
        semantic_largest_component=max((len(c) for c in nx.connected_components(network)), default=0),
        relation_types=dict(Counter(e['predicate'] for e in graph['edges'])))
    for chapter in graph['chapters']:
        chapter['relation_count'] = sum(any(chapter_number(sources[r['page_key']]['name']) == chapter['chapter']
            for r in edge['evidence']) for edge in graph['edges'])


def filter_graph(graph, sources, corrections=None):
    graph = copy.deepcopy(graph)
    entries = {n['id']: n for n in graph.get('vocabulary', vocabulary())}
    corrections = corrections or {'decisions': {}}
    decisions = corrections['decisions']
    audit, kept = [], []
    node_pages = {n['id']: {r['page_key'] for r in n['evidence']} for n in graph['nodes']}
    for edge in graph['edges']:
        override = decisions.get(edge['id'])
        if override and override['decision'] not in ('publish', 'exclude'):
            raise ValueError('人工智能审校记录的处置无效。')
        if override and not override.get('reason'):
            raise ValueError('审校处置必须记录依据。')
        refs = [ref for ref in edge['evidence'] if all(ref['page_key'] in node_pages.get(key, set()) for key in (edge['source'], edge['target'])) and predicate_gate(edge,
                    sources[ref['page_key']]['text'][ref['start']:ref['end']], entries)]
        publish = bool(refs)
        reason = 'original_span_and_predicate_cue_checked' if publish else 'missing_predicate_or_type_support'
        if corrections.get('require_agent_review') and not override:
            publish = False
            reason = 'not_selected_for_release_without_agent_adjudication'
        if override:
            publish = override['decision'] == 'publish'
            reason = override['reason']
            if publish:
                refs = override.get('evidence', refs or edge['evidence'])
        audit.append({'id': edge['id'], 'source': edge['source'], 'predicate': edge['predicate'],
                      'target': edge['target'], 'disposition': 'published' if publish else 'excluded',
                      'reason': reason, 'agent_reviewed': bool(override)})
        if publish:
            kept.append({**edge, 'evidence': refs, 'review_status': 'agent_reviewed' if override else 'model_cross_checked'})
    unknown = set(decisions) - {edge['id'] for edge in graph['edges']}
    audit += [{'id': ident, 'disposition': 'not_in_cross_model_retained_graph',
               'agent_reviewed': True, 'reason': decisions[ident]['reason']} for ident in sorted(unknown)]
    for addition in corrections.get('relations', []):
        predicate = addition['predicate']
        label = {**PREDICATES, **EDITORIAL_PREDICATES}.get(predicate)
        if not label or not addition.get('reason') or not addition.get('evidence'):
            raise ValueError('自主审校新增关系缺少类型、依据或原文。')
        ident = content_hash([addition['source'], predicate, addition['target']])[:20]
        kept = [e for e in kept if e['id'] != ident]
        kept.append({'id': ident, 'source': addition['source'], 'target': addition['target'],
            'predicate': predicate, 'label': label, 'kind': 'semantic', 'review_status': 'agent_reviewed',
            'evidence': addition['evidence']})
        audit.append({'id': ident, 'disposition': 'published', 'reason': addition['reason'],
                      'agent_reviewed': True, 'origin': 'agent_curated_relation'})
    graph['edges'] = kept
    graph['review'].update(predicate_filter=True, agent_reviewed_relations=sum(r['agent_reviewed'] for r in audit),
                          source='course_slides', semantic_proof_claimed=False)
    refresh_metrics(graph, sources)
    return graph, audit


def validate_graph(graph, sources, page_audit, *, require_full=True):
    nodes = {row['id']: row for row in graph['nodes']}
    if len(nodes) != len(graph['nodes']):
        raise ValueError('图谱包含重复概念 ID。')
    entries = {e['id']: e for e in graph.get('vocabulary', vocabulary())}
    all_matches = {}
    def check_ref(ref, endpoint_ids):
        source = sources.get(ref['page_key'])
        if source is None or not 0 <= ref['start'] < ref['end'] <= len(source['text']):
            raise ValueError('图谱证据页或字符偏移无效。')
        if ref['page_key'] not in all_matches:
            all_matches[ref['page_key']] = match_vocabulary(source['text'], list(entries.values()), allow_compound_ocr=True)
        found = all_matches[ref['page_key']]
        for ident in endpoint_ids:
            if not any(ref['start'] <= s['start'] and s['end'] <= ref['end'] for s in found.get(ident, [])):
                raise ValueError('图谱原文片段未包含被引用的概念：' + ident)
    for ident, node in nodes.items():
        if ident not in entries or node['label'] != entries[ident]['label'] or not node['evidence']:
            raise ValueError('概念缺少可用原文依据或规范名称。')
        for ref in node['evidence']:
            check_ref(ref, [ident])
    seen = set()
    for edge in graph['edges']:
        key = edge['source'], edge['predicate'], edge['target']
        if key in seen or edge['source'] == edge['target'] or not {edge['source'], edge['target']} <= set(nodes):
            raise ValueError('图谱包含重复、自环或悬空关系。')
        if edge['predicate'] not in {**PREDICATES, **EDITORIAL_PREDICATES} or not edge['evidence']:
            raise ValueError('关系类型或证据无效。')
        seen.add(key)
        for ref in edge['evidence']:
            check_ref(ref, [edge['source'], edge['target']])
    text_pages = page_audit['text_pages']
    if {r['key'] for r in text_pages} != set(sources):
        raise ValueError('全课扫描记录与证据范围不一致。')
    if any(any(key not in nodes for key in row['concept_ids']) for row in text_pages):
        raise ValueError('页覆盖记录包含未入图的概念。')
    if require_full:
        if {c['chapter'] for c in graph['chapters']} != set(CHAPTERS):
            raise ValueError('未覆盖全部12讲。')
        if len(nodes) < 180 or len(graph['edges']) < 100:
            raise ValueError('核心概念或有据知识关系尚未达到课程发布门槛。')
        if any(c['concepts'] < 8 or c['relation_count'] < 3 for c in graph['chapters']):
            raise ValueError('至少一讲的核心概念或有据关系覆盖不足。')
        if len(page_audit['physical_pages']) != graph['metrics']['physical_pages']:
            raise ValueError('物理页处置记录不完整。')
    return {'passed': True, 'concepts': len(nodes), 'semantic_relations': len(graph['edges']),
            'checked_evidence_pages': len(all_matches), 'dangling_edges': 0, 'self_loops': 0,
            'duplicate_triples': 0, 'unresolved_records': 0}


def export_graph(target, graph, sources):
    network = nx.MultiDiGraph()
    network.add_node('course:nlp', label='自然语言处理 · 全课程', entity_type='course', kind='course')
    for chapter in graph['chapters']:
        ident = f"chapter:{chapter['chapter']}"
        network.add_node(ident, label=f"第{chapter['chapter']}讲 · {chapter['title']}", entity_type='chapter', kind='chapter')
        network.add_edge('course:nlp', ident, key='contains', relation_kind='membership', relation_type='contains_chapter', label='包含章节', evidence='[]')
    for node in graph['nodes']:
        network.add_node(node['id'], label=node['label'], entity_type=node['type'], kind='concept',
            aliases=json.dumps(node['aliases'], ensure_ascii=False),
            chapters=','.join(str(n) for n in node['chapter_ids']),
            evidence=json.dumps(node['evidence'], ensure_ascii=False))
        for chapter in node['chapter_ids']:
            network.add_edge(f'chapter:{chapter}', node['id'], key='discusses', relation_kind='membership', relation_type='discusses', label='本讲涉及', evidence='[]')
    semantic = nx.MultiDiGraph()
    semantic.add_nodes_from((key, attrs) for key, attrs in network.nodes(data=True) if attrs['kind'] == 'concept')
    for edge in graph['edges']:
        refs = [{**ref, 'name': sources[ref['page_key']]['name'], 'page': sources[ref['page_key']]['page_start'],
                 'quote': sources[ref['page_key']]['text'][ref['start']:ref['end']]} for ref in edge['evidence']]
        attrs = {'relation_kind': 'semantic', 'relation_type': edge['predicate'], 'label': edge['label'],
                 'review_status': edge['review_status'], 'evidence': json.dumps(refs, ensure_ascii=False)}
        network.add_edge(edge['source'], edge['target'], key=edge['id'], **attrs)
        semantic.add_edge(edge['source'], edge['target'], key=edge['id'], **attrs)
    nx.write_graphml(network, target / 'graph.graphml')
    nx.write_graphml(semantic, target / 'semantic.graphml')
    for filename, columns, rows in (
        ('nodes.csv', ['id', 'label', 'entity_type', 'kind', 'chapters', 'aliases', 'evidence'],
         [{'id': key, **attrs} for key, attrs in network.nodes(data=True)]),
        ('relations.csv', ['id', 'source', 'target', 'label', 'relation_type', 'relation_kind', 'review_status', 'evidence'],
         [{'id': key, 'source': a, 'target': b, **attrs} for a, b, key, attrs in network.edges(keys=True, data=True)]),
    ):
        with (target / filename).open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)


def publish(root, workspace, *, corrections=None, activate=True):
    graph = read_json(workspace / 'graph.json')
    source_list = read_json(workspace / 'sources.json')
    sources = {s['chunk_id']: s for s in source_list}
    extraction = read_json(workspace / 'extraction-completion.json')
    review = read_json(workspace / 'review-completion.json')
    if (extraction['candidates_sha256'] != digest(workspace / 'bound-candidates.json')
            or review['candidates_sha256'] != extraction['candidates_sha256']
            or review['decisions_sha256'] != digest(workspace / 'review-decisions.json')
            or extraction['batches'] != read_json(workspace / 'build-plan.json')['extraction_batches']):
        raise ValueError('全量抽取或复核尚未完整结束。')
    base_vocabulary = (corrections or {}).get('build_vocabulary', vocabulary())
    if content_hash(base_vocabulary) != graph['spec']['ontology_sha256']:
        raise ValueError('规范词表已变更，不能复用旧构建结果。')
    store = Store(root / 'data')
    valid_sources(store, source_list, expected=graph['spec']['documents'], strict=True)
    page_audit = read_json(workspace / 'pages.json')
    corrections = corrections or {'decisions': {}}
    if corrections.get('vocabulary_updates'):
        page_matches = apply_editorial_vocabulary(graph, sources, corrections, base_vocabulary)
        for page in page_audit['text_pages']:
            page['concept_ids'] = page_matches[page['key']]
    graph, filter_audit = filter_graph(graph, sources, corrections)
    validation = validate_graph(graph, sources, page_audit)
    graph['published_at'] = now()
    ident = content_hash(graph)[:24]
    target = root / 'data/course_graph/releases' / ident
    if target.exists():
        raise ValueError('该图谱发布目录已存在。')
    target.mkdir(parents=True)
    write_json(target / 'graph.json', graph)
    write_json(target / 'sources.json', source_list)
    write_json(target / 'pages.json', page_audit)
    write_json(target / 'quality-audit.json', {'validation': validation, 'relation_filter': filter_audit,
        'model_candidate_audit': read_json(workspace / 'candidate-audit.json'),
        'rejected_bindings': read_json(workspace / 'rejected-bindings.json'),
        'agent_corrections': corrections or {}, 'at': now()})
    write_json(target / 'build-usage.json', read_json(workspace / 'build-usage.json'))
    export_graph(target, graph, sources)
    readme = (
        '# NLP 全课程知识图谱\n\n'
        f"覆盖12讲；扫描{graph['metrics']['scanned_text_pages']}页文本；处置{graph['metrics']['physical_pages']}个物理页。\n\n"
        f"{len(graph['nodes'])}个规范概念，{len(graph['edges'])}条语义关系。\n\n"
        'graph.json 的 nodes/edges 是概念与语义关系；课程层级保存在 chapters 中。\n'
        'graph.graphml 和 CSV 包含课程/章节/概念及两种边，relation_kind 区分 membership 与 semantic。\n'
        'semantic.graphml 仅包含概念与语义关系，可用于检查真实的语义连通性。\n'
        'sources.json 保存课件原文、文件SHA-256与页码；evidence.start/end 为原文字符偏移。\n'
        'pages.json 逐页记录内容分类、概念命中与空白页；并非声称每页都包含可抽取语义关系。\n'
        'quality-audit.json 保存发布检查与候选处置，build-usage.json 保存本地模型账本统计。\n'
        '模型交叉核验与规则筛选不等于形式化语义证明；原课程实验成绩仍对应原冻结版本。\n'
    )
    (target / 'README.md').write_text(readme, encoding='utf-8')
    names = sorted(p.name for p in target.iterdir() if p.is_file())
    files = {name: digest(target / name) for name in names}
    write_json(target / 'bundle-manifest.json', {'id': ident, 'files': files})
    with zipfile.ZipFile(target / 'course-graph.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in [*names, 'bundle-manifest.json']:
            archive.write(target / name, name)
    files.update({'bundle-manifest.json': digest(target / 'bundle-manifest.json'),
                  'course-graph.zip': digest(target / 'course-graph.zip')})
    ready = {'id': ident, 'text_index_id': graph['spec']['text_index_id'], 'files': files,
             'documents': graph['spec']['documents'], 'metrics': graph['metrics'], 'validation': validation,
             'build_workspace': str(workspace.relative_to(root)), 'at': now(),
             'code_sha256': {name: digest(root / name) for name in (
                 'backend/course_graph_build.py', 'backend/course_graph_publish.py', 'backend/course_ontology.py')}}
    write_json(target / 'ready.json', ready)
    if activate:
        valid_sources(store, source_list, expected=ready['documents'], strict=True)
        write_json(root / 'data/course_graph/active.json', {'id': ident, 'ready_sha256': digest(target / 'ready.json')})
    return target, ready


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', required=True)
    parser.add_argument('--corrections')
    parser.add_argument('--candidate-only', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    workspace = (root / args.workspace).resolve()
    if not workspace.is_relative_to(root / 'data/course_graph/builds'):
        raise ValueError('构建工作区必须位于课程图谱目录内。')
    corrections = read_json(Path(args.corrections)) if args.corrections else None
    target, ready = publish(root, workspace, corrections=corrections, activate=not args.candidate_only)
    print(json.dumps({'release': str(target), 'metrics': ready['metrics'], 'validation': ready['validation']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
