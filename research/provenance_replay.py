"""Zero-request post-hoc replay of provenance completion against sealed course outputs."""

import json
from pathlib import Path

import networkx as nx
import tiktoken

from research.evidence_selector import normalize, select
from research.public_benchmark import ROOT, sha256, write_json

PILOT = '622cd368dae87a1f95756f48'


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def replay(root=ROOT):
    root = Path(root)
    folder = root / 'data/research_live_pilots' / PILOT
    plan = read(folder / 'plan.json')
    snapshot = root / 'data/research_snapshots' / plan['spec']['snapshot']['id']
    source = read(snapshot / 'sources.json')
    by_id = {row['chunk_id']: row for row in source}
    graph_path = snapshot / 'index' / plan['spec']['index_id'] / 'graph_chunk_entity_relation.graphml'
    graph = nx.read_graphml(graph_path)
    config = read(root / 'research/configs/provenance_aliases_v1.json')
    groups, identities = [], []
    for group in config['groups']:
        aliases = {normalize(alias) for alias in group['aliases']}
        nodes = [(name, data) for name, data in graph.nodes(data=True) if normalize(name) in aliases]
        chunks = sorted({ident for _, data in nodes for ident in data.get('source_id', '').split('<SEP>') if ident in by_id})
        groups.append({**group, 'sources': chunks})
        identities.append({'canonical': group['id'], 'node_names': [name for name, _ in nodes], 'sources': chunks})
    encoder = tiktoken.get_encoding('cl100k_base')

    def pack(ids):
        selected, parts = [], []
        for ident in ids[:8]:
            row = by_id[ident]
            part = f"[SOURCE document={row['document_id']} chunk={ident}]\n{row['text']}"
            if len(encoder.encode('\n\n'.join(parts + [part]), disallowed_special=())) <= 6000:
                selected.append(row)
                parts.append(part)
        return selected

    rows = []
    for question in plan['spec']['questions']:
        ident = question['id']
        old = read(folder / 'results' / f'{ident}-lightrag.json')
        dense = read(folder / 'results' / f'{ident}-bge.json')
        baseline = [row['chunk_id'] for row in old['retrieval']['citations']]
        ranking = [row['chunk_id'] for row in dense['retrieval']['citations']]
        selected, trace = select(question['question'], baseline, groups, relevance=ranking, limit=8)
        complement = list(dict.fromkeys(ranking[:2] + baseline))[:8]
        expected = {(ev['document_id'], ev['page']) for ev in question['gold_evidence']}
        variants = {}
        for name, order in [('official_graph', baseline), ('dense_quota_control', complement), ('alias_provenance', selected)]:
            context = pack(order)
            delivered = {(row['document_id'], page) for row in context for page in range(row['page_start'], row['page_end'] + 1)}
            variants[name] = {'draft_page_coverage': len(expected & delivered) / len(expected),
                              'sources': [{'chunk_id': r['chunk_id'], 'document_id': r['document_id'], 'name': r['name'],
                                           'page_start': r['page_start'], 'page_end': r['page_end'], 'url': r['url']} for r in context]}
        if variants['official_graph']['draft_page_coverage'] != old['metrics']['draft_page_coverage']:
            raise ValueError('Original context replay differs')
        rows.append({'question_id': ident, 'question': question['question'], 'variants': variants, 'trace': trace})
    summary = {name: {'n': len(rows), 'mean_draft_page_coverage': sum(row['variants'][name]['draft_page_coverage'] for row in rows) / len(rows)}
               for name in ('official_graph', 'dense_quota_control', 'alias_provenance')}
    result = {'kind': 'posthoc_course_alias_provenance_replay', 'pilot_id': PILOT, 'new_model_requests': 0,
              'new_answers_generated': 0, 'independent_validation': False, 'human_gold': False,
              'algorithm_improvement_confirmed': False, 'graph_changed': False, 'summary': summary,
              'identity_groups': identities, 'rows': rows, 'graph_sha256': sha256(graph_path),
              'code_sha256': {name: sha256(root / name) for name in ('research/provenance_replay.py', 'research/evidence_selector.py', 'research/configs/provenance_aliases_v1.json')}}
    write_json(root / 'research/evidence_selection/course_replay.json', result)
    return result


if __name__ == '__main__':
    value = replay()
    print(json.dumps(value['summary'], ensure_ascii=False))
