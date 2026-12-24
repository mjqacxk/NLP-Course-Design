"""Two isolated six-page official LightRAG chapter workspaces and five-mode probes."""
import argparse
import asyncio

import networkx as nx

from research.course_rounds import frozen
from research.local_graph_runtime import make_rag
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from backend.course_text_index import read_json

CAPS = {'requests': 240, 'input_tokens': 1_966_080, 'output_tokens': 180_000}
QUERY_CAPS = {'requests': 80, 'input_tokens': 655_360, 'output_tokens': 40_000}
WORKSPACE = 'chapter'
MODES = ('naive', 'local', 'global', 'hybrid', 'mix')


def audit(target, sources):
    base = target / 'graph' / WORKSPACE
    statuses = read_json(base / 'kv_store_doc_status.json')
    chunks = read_json(base / 'kv_store_text_chunks.json')
    mapping = {}
    for source in sources:
        status = statuses[source['chunk_id']]
        if status['status'] != 'processed' or len(status['chunks_list']) != 1:
            raise ValueError('Incomplete chapter page')
        key = status['chunks_list'][0]
        if chunks[key]['content'].strip() != source['text'].strip():
            raise ValueError('OCR chunk changed')
        mapping[key] = source
    if set(mapping) != set(chunks):
        raise ValueError('Unmapped chapter chunk')
    path = base / 'graph_chunk_entity_relation.graphml'
    graph = nx.read_graphml(path)
    for attrs in [a for _, a in graph.nodes(data=True)] + [a for _, _, a in graph.edges(data=True)]:
        if not attrs.get('source_id') or not set(attrs['source_id'].split('<SEP>')) <= set(mapping):
            raise ValueError('Unmapped graph item')
    return graph, mapping, {'pages': len(sources), 'chunks': len(chunks), 'nodes': graph.number_of_nodes(),
                            'edges': graph.number_of_edges(), 'isolates': len(list(nx.isolates(graph))),
                            'self_loops': nx.number_of_selfloops(graph), 'graph_sha256': sha256(path),
                            'casefold_duplicate_names': len(graph) - len({str(n).casefold().strip() for n in graph})}


async def build_all():
    parent, spec, _ = frozen()
    chapters = read_json(parent / 'chapters.json')
    if content_hash(chapters) != spec['chapters_sha256']:
        raise ValueError('Chapter scope changed')
    registry = {}
    for lecture, sources in chapters.items():
        target = parent / 'chapters' / lecture
        protocol = {'sources_sha256': content_hash(sources), 'caps': CAPS, 'query_caps': QUERY_CAPS,
                    'model': 'qwen3-4b-q4km', 'code_sha256': sha256(ROOT / 'research/course_round_chapters.py')}
        if not (target / 'protocol.json').exists():
            write_json(target / 'protocol.json', protocol)
            write_json(target / 'sources.json', sources)
        elif read_json(target / 'protocol.json') != protocol:
            raise ValueError('Frozen chapter build code changed')
        client = LocalModelSession(target / 'build_inference', caps=CAPS)
        rag = make_rag(target / 'graph', WORKSPACE, client)
        await rag.initialize_storages()
        try:
            for source in sources:
                path = target / 'graph' / WORKSPACE / 'kv_store_doc_status.json'
                if path.exists() and read_json(path).get(source['chunk_id'], {}).get('status') == 'processed':
                    continue
                await rag.ainsert(source['text'], ids=source['chunk_id'], file_paths=source['chunk_id'] + '.pdf')
                print('chapter', lecture, source['page_start'], flush=True)
        finally:
            await rag.finalize_storages()
        graph, mapping, report = audit(target, sources)
        write_json(target / 'source-map.json', mapping)
        write_json(target / 'ready.json', {**report, 'usage': client.stats(), 'at': now()})

        def provenance(attrs):
            return {'properties': attrs, 'review_status': 'pending', 'direction_status': 'unreviewed', 'missing_chunk_ids': [],
                    'sources': [mapping[key] for key in dict.fromkeys(attrs['source_id'].split('<SEP>'))]}
        nodes = [{'id': ident, 'raw_id': ident, 'labels': [ident], **provenance(attrs)} for ident, attrs in sorted(graph.nodes(data=True))]
        edges = [{'source': a, 'target': b, 'raw_id': f'edge-{i}', **provenance(attrs)} for i, (a, b, attrs) in enumerate(sorted(graph.edges(data=True)))]
        write_json(target / 'preview.json', {'index_id': parent.name + '-' + lecture, 'snapshot': report['graph_sha256'],
                    'directed': graph.is_directed(), 'total_nodes': len(nodes), 'total_edges': len(edges), 'nodes': nodes, 'edges': edges})
        release = {**report, 'id': parent.name + '-' + lecture, 'preview_sha256': sha256(target / 'preview.json'),
                   'documents': {s['document_id']: s['document_sha256'] for s in sources}}
        write_json(target / 'release.json', release)
        registry[lecture] = {'title': '第 ' + lecture + ' 讲 · ' + ('语言模型' if lecture == '7' else 'Transformer / Attention'),
                             'folder': str(target.relative_to(ROOT)), **release}
        query = LocalModelSession(target / 'query_inference', caps=QUERY_CAPS)
        rag = make_rag(target / 'graph', WORKSPACE, query)
        await rag.initialize_storages()
        checks = []
        try:
            from lightrag import QueryParam
            for mode in MODES:
                for i, source in enumerate(sources[:3]):
                    path = target / 'retrieval' / f'{mode}-{i}.json'
                    question = source['title'] + '：课件主要介绍了什么概念和方法？'
                    if not path.exists():
                        raw = await rag.aquery_data(question, QueryParam(mode=mode, enable_rerank=False, top_k=8, chunk_top_k=3,
                            max_entity_tokens=800, max_relation_tokens=800, max_total_tokens=3600))
                        write_json(path, raw)
                    data = read_json(path).get('data', {})
                    pages = [mapping[row['chunk_id']]['page_start'] for row in data.get('chunks', [])]
                    checks.append({'mode': mode, 'question': question, 'reference_page': source['page_start'], 'pages': pages,
                                   'hit': source['page_start'] in pages, 'entities': len(data.get('entities', [])),
                                   'relations': len(data.get('relationships', []))})
        finally:
            await rag.finalize_storages()
        write_json(target / 'checks.json', {'observations': checks, 'usage': query.stats(), 'at': now()})
    dest = ROOT / 'data/course_chapters/active.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_json(dest.with_suffix('.candidate.json'), {'chapters': registry, 'published_at': now()})
    dest.with_suffix('.candidate.json').replace(dest)
    return registry


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(asyncio.run(build_all()))
