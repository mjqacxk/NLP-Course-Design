"""Batch-journaled full public-corpus indexing; isolated from course production."""

import argparse
import asyncio
import json
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import networkx as nx

from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.public_local_index import context
from research.reproduction_io import now, write_json
from research.text_runners import DenseTextIndex

CODE = ('research/public_full_index.py', 'research/public_local_index.py', 'research/local_reproduction_client.py',
        'research/local_reproduction_client_v2.py', 'research/reproduction_io.py', 'research/text_runners.py')


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def freeze_plan():
    target = ROOT / 'research/completion/full_execution_plan.json'
    if target.exists():
        plan = read(target)
        if any(sha256(ROOT / name) != expected for name, expected in plan['code_sha256'].items()):
            raise ValueError('Frozen full-index implementation changed')
        return plan
    prerequisites = {name: read(ROOT / 'research/completion' / name) for name in
                     ('preflight_audit.json', 'query_profile_status.json', 'representative_status.json',
                      'graphrag_local_status.json', 'rq_local_status.json')}
    audit, profile, representative, graph, rq = prerequisites.values()
    if not (audit.get('complete') and audit.get('valid_format_and_citation_identity') == 25
            and profile.get('with_original_chunks') == 25 and representative.get('complete')
            and graph.get('state') == 'complete' and rq.get('format_preflight_passed')):
        raise ValueError('All five real local baselines and format preflight must pass before full indexing')
    pointer = read(ROOT / 'research/completion/full_corpus_pointer.json')
    manifest = read(ROOT / pointer['folder'] / 'manifest.json')
    plan = {'schema': 'full-public-local-index-v1', 'corpus_id': pointer['id'], 'preflight_complete': True,
            'preflight_evidence': {name: sha256(ROOT / 'research/completion' / name) for name in prerequisites},
            'code_sha256': {name: sha256(ROOT / name) for name in CODE}, 'chunk_batch': 4, 'concurrency': 1,
            'domain_order': ['mix', 'agriculture', 'cs', 'legal'],
            'index_caps': {name: {'requests': value['chunks'] * 30 + 1000,
                                  'input_tokens': value['chunks'] * 30_000 + 8192,
                                  'output_tokens': value['chunks'] * 6000 + 3072} for name, value in manifest['domains'].items()},
            'local_compute_only': True, 'paid_api_requests_cap': 0,
            'failed_unknown_components': 'retained; stop, do not silently repeat',
            'purpose': 'full shared public indexes for locally adapted paper structure; not an independent effect result',
            'native_operation': 'official ainsert_custom_chunks, fixed4-chunk incremental batches with original document IDs',
            'legal_incremental_analysis': 'separate frozen half/full run required; do not relabel this sequential run as that comparison',
            'frozen_at': now()}
    plan['id'] = content_hash(plan)[:24]
    write_json(target, plan)
    folder = ROOT / 'data/reproduction_local/full_index_plans' / plan['id']
    write_json(folder / 'plan.json', plan)
    for name in CODE:
        path = folder / 'source_original' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / name).read_bytes())
    return plan


async def run(domain, kind, limit_batches=0):
    from lightrag import LightRAG
    from lightrag.utils import EmbeddingFunc
    from lightrag.utils_pipeline import make_custom_chunk_id
    from research.stage5_experiments import run_lock

    plan = freeze_plan()
    folder, spec, rows = context('full', domain)
    client = LocalModelSession(folder / 'inference', caps=spec['local_caps'])
    documents = defaultdict(list)
    for row in rows:
        documents[row['document_id']].append(row)
    rag = None
    workspace = 'pub_' + folder.name[:12]
    began_all = time.perf_counter()
    completed_now = 0

    def status(state, error=None):
        stamps = [read(path) for path in (folder / (kind + '_batches')).glob('*.json')]
        value = {'id': folder.name, 'plan_id': plan['id'], 'domain': domain, 'kind': kind, 'state': state,
                 'selected_chunks': len(rows), 'indexed_chunks': sum(len(row['chunk_ids']) for row in stamps),
                 'completed_batches': len(stamps), 'complete': state == 'complete', 'whole_corpus_index': state == 'complete',
                 'usage': client.stats(), 'paid_api_requests': 0, 'checked_at': now(), 'elapsed_this_invocation_s': time.perf_counter() - began_all}
        if error:
            value['error'] = error
        write_json(folder / (kind + '_summary.json'), value)
        write_json(ROOT / 'research/completion' / ('public_index_' + domain + '_' + kind + '.json'), value)
        return value

    with run_lock(folder):
        status('running')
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
            dense = DenseTextIndex(folder / 'dense', corpus_version=spec['corpus_id'] + '/' + domain,
                                   embed=client.embed, embedding_model='bge-m3-fp16-local', dimension=1024,
                                   chunk_tokens=1200, overlap_tokens=100, batch_size=4)
        try:
            for document_id, chunks in documents.items():
                text_path = ROOT / chunks[0]['path']
                if sha256(text_path) != chunks[0]['sha256']:
                    raise ValueError('Original public document changed')
                text = text_path.read_text('utf-8')
                batches = [chunks[i:i + plan['chunk_batch']] for i in range(0, len(chunks), plan['chunk_batch'])] if rag else [chunks]
                for batch in batches:
                    ids = [make_custom_chunk_id(document_id, row['content']) for row in batch]
                    stamp = folder / (kind + '_batches') / (content_hash(ids)[:32] + '.json')
                    if stamp.exists():
                        saved = read(stamp)
                        if saved['chunk_ids'] != ids or saved['source_sha256'] != chunks[0]['sha256']:
                            raise ValueError('Committed batch identity differs')
                        continue
                    began = time.perf_counter()
                    if rag:
                        await rag.ainsert_custom_chunks(text, [row['content'] for row in batch], doc_id=document_id)
                        stored = await rag.text_chunks.get_by_ids(ids)
                        if len(stored) != len(batch) or any(not item or item['content'] != source['content'] for item, source in zip(stored, batch)):
                            raise ValueError('Native batch did not persist exact source chunks')
                    else:
                        if [row['text'] for row in dense.chunks(document_id, text)] != [row['content'] for row in chunks]:
                            raise ValueError('Dense and official graph chunking differ')
                        await dense.index_document(document_id, text)
                    write_json(stamp, {'document_id': document_id, 'chunk_ids': ids, 'source_sha256': chunks[0]['sha256'],
                                       'elapsed_s': time.perf_counter() - began, 'completed_at': now()})
                    completed_now += 1
                    progress = status('running')
                    print(json.dumps({key: progress[key] for key in ('domain', 'kind', 'indexed_chunks', 'selected_chunks', 'completed_batches')}), flush=True)
                    if limit_batches and completed_now >= limit_batches:
                        return status('bounded_invocation_complete')
        except Exception as exc:
            status('failed', type(exc).__name__ + ': ' + str(exc))
            raise
        finally:
            if rag:
                await rag.finalize_storages()
        expected = {make_custom_chunk_id(row['document_id'], row['content']): row for row in rows}
        if rag:
            graph_dir = folder / 'graph' / workspace
            persisted = read(graph_dir / 'kv_store_text_chunks.json')
            graph = nx.read_graphml(graph_dir / 'graph_chunk_entity_relation.graphml')
            if set(persisted) != set(expected) or any(item['content'] != expected[key]['content'] for key, item in persisted.items()):
                raise ValueError('Final frozen original chunk set differs')
            for _, data in list(graph.nodes(data=True)) + [(f'{a}->{b}', data) for a, b, data in graph.edges(data=True)]:
                if any(key not in expected for key in data.get('source_id', '').split('<SEP>')):
                    raise ValueError('Unknown full graph provenance')
            write_json(folder / 'graph_quality.json', {'entities': len(graph), 'relations': graph.number_of_edges(),
                       'isolated': len(list(nx.isolates(graph))), 'source_chunks_verified': len(persisted), 'unknown_sources': 0, 'checked_at': now()})
        else:
            with closing(sqlite3.connect((folder / 'dense/vectors.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
                actual = db.execute('SELECT count(*) FROM chunks').fetchone()[0]
            if actual != len(rows):
                raise ValueError('Final dense chunk count differs')
        return status('complete')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'run'))
    parser.add_argument('--domain', choices=('mix', 'agriculture', 'cs', 'legal'), default='mix')
    parser.add_argument('--kind', choices=('dense', 'graph'), default='graph')
    parser.add_argument('--limit-batches', type=int, default=0)
    args = parser.parse_args()
    if args.limit_batches < 0:
        parser.error('Batch limit must be nonnegative')
    value = freeze_plan() if args.command == 'freeze' else asyncio.run(run(args.domain, args.kind, args.limit_batches))
    print(json.dumps(value, ensure_ascii=False))


if __name__ == '__main__':
    main()
