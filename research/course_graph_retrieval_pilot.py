"""Compare text and one-hop course graph retrieval on frozen two-hop development questions."""
import argparse
import asyncio
from collections import defaultdict
import json
from pathlib import Path
import re

from backend.atomic_io import write_json
from backend.config import ROOT
from backend.course_explanation import CONTEXT_BUDGET, PAGE_LIMIT, ranked_comparison_pages
from backend.course_graph import CourseGraphService
from backend.course_text_index import CourseTextService
from backend.store import Store
from backend.text_baseline import pack_chunks


def graph_pages(question, graph, pages):
    nodes = {}
    for node in graph['nodes']:
        for alias in {node['label'], node['id'], *node['aliases']}:
            needle = re.sub(r'\s+', '', alias)
            if len(needle) < 2:
                continue
            word = r'\s*'.join(map(re.escape, needle))
            if re.search(rf'(?<![a-z0-9]){word}(?![a-z0-9])', question, re.I):
                nodes[node['id']] = max(len(needle), nodes.get(node['id'], 0))
    refs = defaultdict(list)
    for edge in graph['edges']:
        if edge['kind'] != 'semantic':
            continue
        endpoints = {edge['source'], edge['target']}
        if not endpoints.intersection(nodes):
            continue
        score = (len(endpoints.intersection(nodes)), sum(nodes.get(node, 0) for node in endpoints))
        for ref in edge['evidence']:
            if ref['page_key'] in pages:
                refs[ref['page_key']].append(score)
    ordered = sorted(refs, key=lambda key: (-max(refs[key])[0], -max(refs[key])[1], -len(refs[key]), key))
    return [pages[key] for key in ordered[:4]]


async def run(root):
    store = Store(root / 'data')
    service = CourseTextService(root, store, enabled=True, lock=asyncio.Lock())
    graph_service = CourseGraphService(root, store)
    _, ready, graph, _ = await asyncio.to_thread(graph_service.load)
    index = service.index()
    if ready['text_index_id'] != index.id:
        raise ValueError('The published graph and text snapshots differ')
    allowed = service.allowed(index)
    pages = {row['chunk_id']: row for row in index.sources if row['document_id'] in allowed}
    pointer = json.loads((root / 'research/course_two_hop/pointer.json').read_text('utf-8'))
    cases = json.loads((root / pointer['folder'] / 'cases.json').read_text('utf-8'))
    rows = []
    for case in cases:
        question = case['question']
        scope, dense = await service.search(question, limit=12)
        if scope['id'] != index.id:
            raise ValueError('The published text snapshot changed during the experiment')
        # Both expanded arms retain the same first four pages and propose at most four new pages.
        base, remainder = dense[:4], dense[4:]
        base_ids = {row['chunk_id'] for row in base}
        lexical = []
        for hit in store.search(question, limit=30):
            row = pages.get(f"{hit['document_id']}-p{hit['page']}")
            if row and row['chunk_id'] not in base_ids:
                lexical.append(row)
        related = [row for row in graph_pages(question, graph, pages) if row['chunk_id'] not in base_ids]
        methods = {'text': dense,
                   'text_plus_lexical': [*base, *lexical[:4], *remainder],
                   'text_plus_graph': [*base, *related[:4], *remainder]}
        refs = {tuple(case[key]['source']) for key in ('bridge', 'final')}
        record = {'id': case['id'], 'question': question, 'reference_pages': sorted(refs), 'methods': {}}
        for method, candidates in methods.items():
            selected, budget = pack_chunks(ranked_comparison_pages([], candidates), CONTEXT_BUDGET, limit=PAGE_LIMIT)
            observed = {(graph_service.chapter_of(row['name']), row['page_start']) for row in selected}
            record['methods'][method] = {'selected': sorted(observed), 'reference_pages_hit': len(refs & observed),
                                         'all_reference_pages_hit': refs <= observed, **budget}
        rows.append(record)
    totals = {method: {'all_reference_pages_hit': sum(row['methods'][method]['all_reference_pages_hit'] for row in rows),
                       'reference_pages_hit': sum(row['methods'][method]['reference_pages_hit'] for row in rows)}
              for method in methods}
    return {'scope': 'Previously exposed questions, retrieval only, no generative scoring',
            'text_index_id': index.id, 'graph_id': ready['id'], 'dataset_id': pointer['id'],
            'questions': len(rows), 'results': totals, 'rows': rows, 'generation_requests': 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(run(ROOT))
    write_json(args.output, result)
    print(json.dumps({key: result[key] for key in ('questions', 'results', 'generation_requests')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
