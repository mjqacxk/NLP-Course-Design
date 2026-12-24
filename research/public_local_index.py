"""Full-source local indexes, with a representative1200-token preflight first."""

import argparse
import asyncio
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path

import networkx as nx

from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.text_runners import DenseTextIndex


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def context(scope, domain):
    pointer = read(ROOT / 'research/completion/full_corpus_pointer.json')
    corpus = ROOT / pointer['folder']
    manifest = read(corpus / 'manifest.json')
    if sha256(corpus / 'manifest.json') != pointer['manifest_sha256'] or sha256(corpus / 'chunks.sqlite') != manifest['chunks_sqlite_sha256']:
        raise ValueError('Frozen full public corpus differs')
    with sqlite3.connect((corpus / 'chunks.sqlite').as_uri() + '?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(row) for row in db.execute('SELECT chunks.*,documents.domain,documents.path,documents.sha256 FROM chunks JOIN documents ON chunks.document_id=documents.id ORDER BY documents.domain,documents.id,chunks.start_token')]
    if scope == 'representative12':
        selected = []
        for name in ('agriculture', 'cs', 'legal', 'mix'):
            group = [row for row in rows if row['domain'] == name]
            first_id = group[0]['document_id']
            group = [row for row in group if row['document_id'] == first_id]
            selected += [group[index] for index in sorted({0, len(group) // 2, len(group) - 1})]
        rows = selected
        caps = {'requests': 1500, 'input_tokens': 9_000_000, 'output_tokens': 1_000_000}
    else:
        plan = read(ROOT / 'research/completion/full_execution_plan.json')
        if plan.get('corpus_id') != pointer['id'] or not plan.get('preflight_complete'):
            raise ValueError('Complete real preflight and freeze full local execution plan first')
        rows = [row for row in rows if row['domain'] == domain]
        caps = plan['index_caps'][domain]
    spec = {'corpus_id': pointer['id'], 'source_manifest_sha256': pointer['manifest_sha256'], 'scope': scope, 'domain': domain,
            'selected_chunks_sha256': content_hash(rows), 'selected_chunks': len(rows), 'local_caps': caps,
            'model': read(ROOT / 'data/local_runtime/runtime_spec.json')['model'],
            'embedding': read(ROOT / 'research/completion/local_embedding_spec.json'),
            'official_lightrag': '1.5.7', 'core_audit_sha256': sha256(ROOT / 'research/completion/installed_core_audit.json'),
            'gleaning': 1, 'max_records': 24, 'max_entities': 12, 'json_schema': True,
            'tokenizer': 'cl100k_base', 'chunk_tokens': 1200, 'overlap': 100,
            'code_sha256': {name: sha256(ROOT / name) for name in ('research/public_local_index.py', 'research/local_reproduction_client.py', 'research/local_reproduction_client_v2.py',
                                                                'research/reproduction_io.py', 'research/text_runners.py')}}
    ident = content_hash(spec)[:24]
    folder = ROOT / 'data/reproduction_local/public_indexes' / ident
    if (folder / 'protocol.json').exists() and read(folder / 'protocol.json')['spec'] != spec:
        raise ValueError('Public local index protocol differs')
    if not (folder / 'protocol.json').exists():
        write_json(folder / 'protocol.json', {'id': ident, 'spec': spec, 'frozen_at': now()})
    write_json(folder / 'sources.json', rows)
    return folder, spec, rows


async def execute(scope, domain, kind):
    from lightrag import LightRAG
    from lightrag.utils import EmbeddingFunc
    from lightrag.utils_pipeline import make_custom_chunk_id
    folder, spec, rows = context(scope, domain)
    client = LocalModelSession(folder / 'inference', caps=spec['local_caps'])
    documents = defaultdict(list)
    for row in rows:
        documents[row['document_id']].append(row)
    rag = None
    workspace = 'pub_' + folder.name[:12]
    if kind == 'graph':
        async def llm(*args, **kwargs):
            return await client.llm(*args, **kwargs)

        async def embed(*args, **kwargs):
            return await client.embed(*args, **kwargs)

        rag = LightRAG(working_dir=str(folder / 'graph'), workspace=workspace,
                       llm_model_func=llm, llm_model_name='qwen3-4b-q4km',
                       embedding_func=EmbeddingFunc(embedding_dim=1024, max_token_size=8192, func=embed,
                                                    model_name='bge-m3-fp16-local', send_dimensions=False),
                       llm_model_max_async=1, embedding_func_max_async=1, max_parallel_insert=1, embedding_batch_num=4,
                       entity_extraction_use_json=True, entity_extract_max_records=24, entity_extract_max_entities=12,
                       entity_extract_max_gleaning=1, enable_llm_cache=False, default_llm_timeout=300,
                       default_embedding_timeout=120, max_total_tokens=4000, addon_params={'language': 'English'})
        await rag.initialize_storages()
    else:
        if scope != 'full':
            raise ValueError('Representative corpus uses custom selected chunks, not a misleading full-document dense index')
        dense = DenseTextIndex(folder / 'dense', corpus_version=spec['corpus_id'] + '/' + domain,
                               embed=client.embed, embedding_model='bge-m3-fp16-local', dimension=1024,
                               chunk_tokens=1200, overlap_tokens=100, batch_size=8)
    try:
        for index, (document_id, chunks) in enumerate(documents.items()):
            stamp = folder / (kind + '_done') / (document_id + '.json')
            if not stamp.exists():
                text_path = ROOT / chunks[0]['path']
                if sha256(text_path) != chunks[0]['sha256']:
                    raise ValueError('Original document bytes differ')
                text = text_path.read_text('utf-8')
                began = time.perf_counter()
                if rag:
                    await rag.ainsert_custom_chunks(text, [row['content'] for row in chunks], doc_id=document_id)
                else:
                    await dense.index_document(document_id, text)
                    expected = [row['content'] for row in chunks]
                    if [row['text'] for row in dense.chunks(document_id, text)] != expected:
                        raise ValueError('Dense/graph source chunks differ')
                write_json(stamp, {'document_id': document_id, 'selected_chunks': len(chunks), 'elapsed_s': time.perf_counter() - began,
                                   'completed_at': now(), 'source_sha256': chunks[0]['sha256']})
            print(json.dumps({'scope': scope, 'domain': domain, 'kind': kind, 'documents_complete': index + 1, 'documents_planned': len(documents)}), flush=True)
    finally:
        if rag:
            await rag.finalize_storages()
    report = {'id': folder.name, 'scope': scope, 'domain': domain, 'kind': kind, 'selected_chunks': len(rows),
              'documents': len(documents), 'complete': len(list((folder / (kind + '_done')).glob('*.json'))) == len(documents),
              'usage': client.stats(), 'checked_at': now(), 'paid_api_requests': 0, 'whole_corpus_index': scope == 'full'}
    if kind == 'graph':
        graph_dir = folder / 'graph' / workspace
        graph = nx.read_graphml(graph_dir / 'graph_chunk_entity_relation.graphml')
        chunk_map = {make_custom_chunk_id(row['document_id'], row['content']): row for row in rows}
        persisted = read(graph_dir / 'kv_store_text_chunks.json')
        if set(persisted) != set(chunk_map) or any(persisted[key]['content'] != row['content'] for key, row in chunk_map.items()):
            raise ValueError('Actual official graph source chunks differ from frozen token slices')
        unknown = [(name, key) for name, data in graph.nodes(data=True) for key in data.get('source_id', '').split('<SEP>') if key not in chunk_map]
        if unknown:
            raise ValueError('Untracked full-source graph nodes')
        report.update(entities=len(graph), relations=graph.number_of_edges(), source_chunks_verified=len(persisted))
    write_json(folder / (kind + '_summary.json'), report)
    target = 'representative_status.json' if scope == 'representative12' else ('public_index_' + domain + '_' + kind + '.json')
    write_json(ROOT / 'research/completion' / target, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scope', choices=('representative12', 'full'), default='representative12')
    parser.add_argument('--domain', choices=('agriculture', 'cs', 'legal', 'mix'), default='mix')
    parser.add_argument('--kind', choices=('graph', 'dense'), default='graph')
    args = parser.parse_args()
    print(json.dumps(asyncio.run(execute(args.scope, args.domain, args.kind)), ensure_ascii=False))


if __name__ == '__main__':
    main()
