"""Isolated official LightRAG graph for four new knowledge-graph lecture pages."""

import argparse
import asyncio
import json

import networkx as nx

from backend.course_demo import folder
from backend.course_text_index import index_folder, read_json, root_folder
from research.local_graph_runtime import OPTIONS, make_rag
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


OUT = ROOT / 'research/course_chapter_graph'
WORKSPACE = 'lec12_chapter'
PAGES = (4, 7, 20, 36)
BUILD_CAPS = {'requests': 100, 'input_tokens': 819_200, 'output_tokens': 80_000}
QUERY_CAPS = {'requests': 50, 'input_tokens': 409_600, 'output_tokens': 20_000}
QUESTIONS = (
    ('system', '知识图谱作为系统工程，课件列出了哪些研究内容？', 4),
    ('types', '课件按主要内容把知识图谱分为哪几类？', 7),
    ('sparse', '为什么属性表存储稀疏知识图谱会浪费空间？', 20),
    ('extraction', '课件的 Apple 知识抽取示例，把 iPhone 和 Apple 之间标成什么关系？', 36),
)
MODES = ('naive', 'local', 'global', 'hybrid', 'mix')


def prepare():
    text_id = read_json(root_folder(ROOT) / 'active.json')['id']
    corpus = read_json(index_folder(ROOT, text_id) / 'sources.json')
    sources = [row for row in corpus if row['name'].startswith('lec12 ') and row['page_start'] in PAGES]
    if len(sources) != len(PAGES) or sorted(row['page_start'] for row in sources) != list(PAGES):
        raise ValueError('Missing chapter OCR')
    excluded = {(row['document_id'], row['page_start']) for row in read_json(folder() / 'sources.json')}
    reserved = read_json(ROOT / 'data/reproduction_local/course_sources/e27bb21e219a136a3500a290/sources.json')
    excluded.update((row['document_id'], row['physical_page']) for row in reserved)
    if any((row['document_id'], row['page_start']) in excluded for row in sources):
        raise ValueError('Chapter pilot overlaps a protected study source')
    spec = {'sources_sha256': content_hash(sources), 'text_index': text_id, 'pages': PAGES, 'questions': QUESTIONS,
            'modes': MODES, 'lightrag': '1.5.7', 'options': OPTIONS, 'embedding': 'bge-m3-fp16-local',
            'build_caps': BUILD_CAPS, 'query_caps': QUERY_CAPS, 'paid_api_request_cap': 0,
            'code_sha256': {name: sha256(ROOT / name) for name in (
                'research/course_chapter_graph.py', 'research/local_graph_runtime.py',
                'research/local_reproduction_client_v2.py', 'research/local_reproduction_client.py')}}
    target = OUT / content_hash(spec)[:24]
    if not (target / 'protocol.json').exists():
        write_json(target / 'sources.json', sources)
        write_json(target / 'protocol.json', {'spec': spec, 'frozen_at': now()})
    write_json(OUT / 'pointer.json', {'id': target.name})
    return target


def frozen(target):
    spec = read_json(target / 'protocol.json')['spec']
    sources = read_json(target / 'sources.json')
    if content_hash(spec)[:24] != target.name or content_hash(sources) != spec['sources_sha256']:
        raise ValueError('Frozen chapter inputs changed')
    return spec, sources


def audit_graph(target, sources):
    base = target / 'graph' / WORKSPACE
    status = read_json(base / 'kv_store_doc_status.json')
    chunks = read_json(base / 'kv_store_text_chunks.json')
    source_map = {}
    for source in sources:
        record = status[source['chunk_id']]
        if record['status'] != 'processed' or len(record['chunks_list']) != 1:
            raise ValueError('Chapter page not fully processed')
        chunk_id = record['chunks_list'][0]
        if chunks[chunk_id]['content'].strip() != source['text'].strip():
            raise ValueError('Stored chunk differs from OCR page')
        source_map[chunk_id] = source
    if set(chunks) != set(source_map) or len(source_map) != len(sources):
        raise ValueError('Unexpected or duplicate chapter chunks')
    graph = nx.read_graphml(base / 'graph_chunk_entity_relation.graphml')
    for attrs in [node for _, node in graph.nodes(data=True)] + [edge for _, _, edge in graph.edges(data=True)]:
        ids = set(attrs.get('source_id', '').split('<SEP>'))
        if not ids or not ids <= set(source_map):
            raise ValueError('Unmapped graph provenance')
    vectors = read_json(base / 'vdb_chunks.json')
    if vectors['embedding_dim'] != 1024 or len(vectors['data']) != len(chunks) or graph.number_of_edges() == 0:
        raise ValueError('Missing chapter graph or vector storage')
    return source_map, {'pages': len(sources), 'chunks': len(chunks), 'nodes': graph.number_of_nodes(),
                        'edges': graph.number_of_edges(), 'isolate_nodes': len(list(nx.isolates(graph))),
                        'mapped_edges': graph.number_of_edges(), 'embedding_dim': 1024}


async def build(target):
    spec, sources = frozen(target)
    if (target / 'ready.json').exists():
        audit_graph(target, sources)
        return read_json(target / 'ready.json')
    if any(sha256(ROOT / path) != checksum for path, checksum in spec['code_sha256'].items()):
        raise ValueError('Chapter code differs from frozen build')
    client = LocalModelSession(target / 'build_inference', caps=spec['build_caps'])
    rag = make_rag(target / 'graph', WORKSPACE, client)
    await rag.initialize_storages()
    try:
        for source in sources:
            ident = source['chunk_id']
            status = target / 'graph' / WORKSPACE / 'kv_store_doc_status.json'
            if status.exists() and read_json(status).get(ident, {}).get('status') == 'processed':
                continue
            await rag.ainsert(source['text'], ids=ident, file_paths=ident + '.pdf')
            print('Page', source['page_start'], flush=True)
    finally:
        await rag.finalize_storages()
    source_map, report = audit_graph(target, sources)
    write_json(target / 'source-map.json', source_map)
    result = {**report, 'id': target.name, 'usage': client.stats(), 'at': now()}
    write_json(target / 'ready.json', result)
    return result


async def check(target):
    from lightrag import QueryParam

    spec, sources = frozen(target)
    source_map, graph = audit_graph(target, sources)
    client = LocalModelSession(target / 'query_inference', caps=spec['query_caps'])
    rag = make_rag(target / 'graph', WORKSPACE, client)
    await rag.initialize_storages()
    observations = []
    try:
        for mode in spec['modes']:
            for name, question, expected in spec['questions']:
                path = target / 'retrieval' / f'{mode}-{name}.json'
                if not path.exists():
                    raw = await rag.aquery_data(question, QueryParam(mode=mode, enable_rerank=False, top_k=8,
                        chunk_top_k=3, max_entity_tokens=800, max_relation_tokens=800, max_total_tokens=3600))
                    write_json(path, raw)
                data = read_json(path).get('data', {})
                chunks = [row['chunk_id'] for row in data.get('chunks', [])]
                pages = [source_map[key]['page_start'] for key in chunks]
                observations.append({'question': name, 'mode': mode, 'expected': expected, 'pages': pages,
                                     'hit': expected in pages, 'entities': len(data.get('entities', [])),
                                     'relations': len(data.get('relationships', []))})
    finally:
        await rag.finalize_storages()
    result = {'id': target.name, 'graph': graph, 'observations': observations, 'usage': client.stats(),
              'hits': {mode: sum(row['hit'] for row in observations if row['mode'] == mode) for mode in spec['modes']},
              'at': now()}
    write_json(target / 'checks.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'build', 'check'))
    args = parser.parse_args()
    if args.command == 'prepare':
        print(prepare())
    else:
        target = OUT / read_json(OUT / 'pointer.json')['id']
        report = asyncio.run(build(target) if args.command == 'build' else check(target))
        print(json.dumps({key: value for key, value in report.items() if key != 'observations'}, ensure_ascii=False))
