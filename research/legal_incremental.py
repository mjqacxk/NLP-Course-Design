"""Independent Legal half-build/reload/append experiment against full rebuild."""

import argparse
import asyncio
import json
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import httpx
import networkx as nx

from research.local_reproduction_client_v2 import LocalModelSession
from research.local_graph_runtime import make_rag
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.public_local_index import context
from research.reproduction_io import now, write_json

CODE = ('research/legal_incremental.py', 'research/local_graph_runtime.py', 'research/public_full_index.py', 'research/public_local_index.py',
        'research/local_reproduction_client.py', 'research/local_reproduction_client_v2.py', 'research/reproduction_io.py')


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def split_documents(rows):
    documents = defaultdict(list)
    for row in rows:
        documents[row['document_id']].append(row)
    if len(documents) != 94 or list(documents) != sorted(documents):
        raise ValueError('Legal requires all94 documents in the canonical frozen order')
    ids = list(documents)
    return documents, ids[:47], ids[47:]


def prepare():
    reference, original, rows = context('full', 'legal')
    _, prefix, suffix = split_documents(rows)
    spec = {'schema': 'legal-half-reload-append-v1', 'corpus_id': original['corpus_id'],
            'reference_index_id': reference.name, 'reference_index_folder': reference.relative_to(ROOT).as_posix(),
            'reference_protocol_sha256': sha256(reference / 'protocol.json'),
            'source_rows_sha256': content_hash(rows), 'prefix_document_ids': prefix, 'suffix_document_ids': suffix,
            'chunk_batch': 4, 'prefix_documents': 47, 'suffix_documents': 47,
            'model': original['model'], 'embedding': original['embedding'], 'local_caps': original['local_caps'],
            'official_lightrag': '1.5.7', 'gleaning': 1, 'max_records': 24, 'max_entities': 12,
            'summary_context_size': 4000,
            'code_sha256': {name: sha256(ROOT / name) for name in CODE},
            'execution': 'new empty independent graph ->47 documents -> finalize -> new process reload -> append remaining47',
            'cache_policy': 'new independent persistent ledger; no reference response/vector files copied; only same-run legitimate prefix cache can be reused',
            'cost_scope': 'full reference shared chunk-vector plus graph build versus independent graph append; input/output/embedding stages separately reported',
            'timing_scope': 'actual request elapsed and active insert-batch time; downtime, model loading and full dense-index CPU overhead are separate, no cold wall-clock speedup claim',
            'probe_scope': 'six exact original-chunk persistence/retrieval probes, not natural-question accuracy',
            'local_compute_only': True, 'paid_api_request_cap': 0, 'original_paper_update_details_reproduced': False}
    ident = content_hash(spec)[:24]
    folder = ROOT / 'data/reproduction_local/legal_update_studies' / ident
    if (folder / 'protocol.json').exists():
        if read(folder / 'protocol.json')['spec'] != spec:
            raise ValueError('Frozen Legal update protocol changed')
    else:
        write_json(folder / 'protocol.json', {'id': ident, 'spec': spec, 'frozen_at': now()})
        for name in CODE:
            target = folder / 'source_original' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / name).read_bytes())
    write_json(ROOT / 'research/completion/legal_incremental_pointer.json', {'id': ident, 'folder': folder.relative_to(ROOT).as_posix()})
    return folder, spec, rows


def progress(folder, rows):
    documents, prefix, suffix = split_documents(rows)
    stamps = [read(path) for path in (folder / 'batches').glob('*.json')]
    counts = defaultdict(int)
    for stamp in stamps:
        counts[stamp['document_id']] += len(stamp['chunk_ids'])
    for key, count in counts.items():
        if key not in documents or count > len(documents[key]):
            raise ValueError('Legal committed chunks exceed the frozen source set')
    finished = [key for key, chunks in documents.items() if counts[key] == len(chunks)]
    complete = read(folder / 'completed.json') if (folder / 'completed.json').exists() else {}
    committed_all = len(finished) == 94 and sum(counts.values()) == len(rows)
    return {'id': folder.name, 'prefix_documents': sum(key in finished for key in prefix),
            'suffix_documents': sum(key in finished for key in suffix), 'planned_documents': 94,
            'indexed_chunks': sum(counts.values()), 'planned_chunks': len(rows),
            'reload_verified': (folder / 'reload_verified.json').exists(),
            'complete': bool(complete) and committed_all and (folder / 'reload_verified.json').exists(),
            'all_retrieval_probes_passed': complete.get('all_probes_passed'),
            'paid_api_requests': 0, 'checked_at': now()}


def publish(folder, rows):
    value = progress(folder, rows)
    write_json(folder / 'summary.json', value)
    write_json(ROOT / 'research/completion/legal_incremental_status.json', value)
    return value


def ledger_cost(folder):
    path = folder / 'ledger.sqlite'
    if not path.exists():
        return {'requests': 0, 'by_kind': {}, 'unknown_requests': 0}
    totals = defaultdict(lambda: {'requests': 0, 'input_tokens_charged': 0, 'output_tokens_charged': 0, 'request_wall_s': 0.0})
    unknown = 0
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        for key, kind, state, inputs, outputs, digest in db.execute('SELECT id,kind,state,input_reserve,output_reserve,receipt_sha256 FROM requests'):
            item = totals[kind]
            item['requests'] += 1
            item['input_tokens_charged'] += inputs
            item['output_tokens_charged'] += outputs
            receipt = folder / 'requests' / (key + '.json')
            if state != 'success':
                unknown += 1
            if digest:
                if sha256(receipt) != digest:
                    raise ValueError('Legal cost receipt hash differs')
                recorded = read(receipt)
                if recorded['id'] != key or content_hash([recorded['endpoint'], recorded['request_json']]) != key:
                    raise ValueError('Legal cost receipt request identity differs')
                item['request_wall_s'] += recorded.get('elapsed_s', 0)
    return {'requests': sum(row['requests'] for row in totals.values()), 'by_kind': dict(totals), 'unknown_requests': unknown}


def cost_difference(total, prefix):
    kinds = set(total['by_kind']) | set(prefix['by_kind'])
    result = {}
    for kind in kinds:
        a, b = total['by_kind'].get(kind, {}), prefix['by_kind'].get(kind, {})
        result[kind] = {key: a.get(key, 0) - b.get(key, 0) for key in
                        ('requests', 'input_tokens_charged', 'output_tokens_charged', 'request_wall_s')}
        if any(value < -1e-7 for value in result[kind].values()):
            raise ValueError('Persistent Legal counts decreased across the update boundary')
    return {'requests': total['requests'] - prefix['requests'], 'by_kind': result,
            'unknown_requests': total['unknown_requests'] - prefix['unknown_requests']}


def comparison(folder, spec):
    completed = read(folder / 'completed.json')
    prefix = read(folder / 'reload_verified.json')['prefix_cost_before_update']
    reference = ROOT / spec['reference_index_folder']
    reference_quality = read(reference / 'graph_quality.json')
    own_batches = [read(path) for path in (folder / 'batches').glob('*.json')]
    return {'full_reference_cost': ledger_cost(reference / 'inference'), 'prefix_cost': prefix,
            'append_cost_excluding_retrieval_probes': cost_difference(completed['build_cost_before_probes'], prefix),
            'independent_total_build_cost': completed['build_cost_before_probes'],
            'prefix_active_insert_batch_s': sum(row['elapsed_s'] for row in own_batches if row['phase'] == 'prefix'),
            'append_active_insert_batch_s': sum(row['elapsed_s'] for row in own_batches if row['phase'] == 'append'),
            'full_reference_graph_active_batch_s': sum(read(path)['elapsed_s'] for path in (reference / 'graph_batches').glob('*.json')),
            'full_reference_chunk_embedding_active_batch_s': sum(read(path)['elapsed_s'] for path in (reference / 'dense_batches').glob('*.json')),
            'reference_graph': reference_quality,
            'updated_graph': {key: completed[key] for key in ('entities', 'relations', 'source_chunks_verified', 'unknown_sources')},
            'source_preservation_and_probes': completed['probe_results'], 'all_probes_passed': completed['all_probes_passed'],
            'timing_scope': spec['timing_scope'], 'cost_scope': spec['cost_scope'], 'paid_api_requests': 0,
            'completed_at': now()}


async def advance(limit):
    from lightrag import QueryParam
    from lightrag.utils_pipeline import make_custom_chunk_id

    folder, spec, rows = prepare()
    if (folder / 'completed.json').exists():
        if not progress(folder, rows)['complete']:
            raise ValueError('Completed Legal record has missing source commitments; restore before resuming')
        if not (folder / 'cost_comparison.json').exists():
            write_json(folder / 'cost_comparison.json', comparison(folder, spec))
        return publish(folder, rows)
    reference_status = ROOT / 'research/completion/public_index_legal_graph.json'
    if not reference_status.exists() or not read(reference_status).get('complete'):
        raise ValueError('Finish the independent full Legal reference before the append experiment')
    if read(reference_status)['id'] != spec['reference_index_id']:
        raise ValueError('The full Legal reference belongs to a different frozen index')
    quality = read(ROOT / spec['reference_index_folder'] / 'graph_quality.json')
    if quality['source_chunks_verified'] != len(rows) or quality['unknown_sources']:
        raise ValueError('Full Legal original sources have not passed their native index audit')
    with httpx.Client(timeout=15, trust_env=False) as health:
        value = health.get('http://127.0.0.1:8777/props')
        value.raise_for_status()
        if value.json().get('model_alias') != 'qwen3-4b-q4km':
            raise ValueError('Pinned primary local model is not serving')
    documents, prefix, suffix = split_documents(rows)
    client = LocalModelSession(folder / 'inference', caps=spec['local_caps'])
    workspace = 'legal_' + folder.name[:12]
    rag = make_rag(folder / 'graph', workspace, client)
    began = time.perf_counter()
    await rag.initialize_storages()
    reload_s = time.perf_counter() - began
    prefix_ids = {make_custom_chunk_id(key, row['content']) for key in prefix for row in documents[key]}
    all_ids = {make_custom_chunk_id(row['document_id'], row['content']): row for row in rows}
    try:
        state = progress(folder, rows)
        if state['prefix_documents'] == 47 and not state['reload_verified']:
            existing = read(folder / 'graph' / workspace / 'kv_store_text_chunks.json')
            if set(existing) != prefix_ids:
                raise ValueError('Append data appeared before the frozen reload boundary')
            stored = await rag.text_chunks.get_by_ids(sorted(prefix_ids))
            if any(not row or row['content'] != all_ids[key]['content'] for key, row in zip(sorted(prefix_ids), stored)):
                raise ValueError('Original prefix source chunks did not survive reload')
            write_json(folder / 'reload_verified.json', {'prefix_chunks': len(prefix_ids), 'reload_s': reload_s,
                       'prefix_cost_before_update': ledger_cost(folder / 'inference'), 'checked_at': now()})
        phase = prefix if state['prefix_documents'] < 47 else suffix
        added = 0
        for document_id in phase:
            chunks = documents[document_id]
            source_path = ROOT / chunks[0]['path']
            if sha256(source_path) != chunks[0]['sha256']:
                raise ValueError('Frozen original Legal document changed')
            original = source_path.read_text('utf-8')
            for start in range(0, len(chunks), 4):
                batch = chunks[start:start + 4]
                ids = [make_custom_chunk_id(document_id, row['content']) for row in batch]
                stamp = folder / 'batches' / (content_hash(ids)[:32] + '.json')
                if stamp.exists():
                    if read(stamp)['chunk_ids'] != ids:
                        raise ValueError('Committed Legal batch identity changed')
                    continue
                before, began = client.stats(), time.perf_counter()
                await rag.ainsert_custom_chunks(original, [row['content'] for row in batch], doc_id=document_id)
                stored = await rag.text_chunks.get_by_ids(ids)
                if any(not item or item['content'] != row['content'] for item, row in zip(stored, batch)):
                    raise ValueError('Legal update did not persist exact original chunks')
                write_json(stamp, {'document_id': document_id, 'chunk_ids': ids, 'phase': 'prefix' if document_id in prefix else 'append',
                           'elapsed_s': time.perf_counter() - began, 'usage_before': before, 'usage_after': client.stats(), 'completed_at': now()})
                added += 1
                publish(folder, rows)
                if limit and added >= limit:
                    return publish(folder, rows)
        if phase == prefix:
            # Finalization here and another CLI invocation are required before
            # any suffix insertion. The prefix model budget is never reset.
            write_json(folder / 'prefix_complete.json', {'cost': ledger_cost(folder / 'inference'), 'completed_at': now()})
            return publish(folder, rows)
        chunks = read(folder / 'graph' / workspace / 'kv_store_text_chunks.json')
        if set(chunks) != set(all_ids) or any(row['content'] != all_ids[key]['content'] for key, row in chunks.items()):
            raise ValueError('Legal append lost or changed an original source chunk')
        graph = nx.read_graphml(folder / 'graph' / workspace / 'graph_chunk_entity_relation.graphml')
        for _, data in list(graph.nodes(data=True)) + [(f'{a}->{b}', data) for a, b, data in graph.edges(data=True)]:
            if any(key not in all_ids for key in data.get('source_id', '').split('<SEP>')):
                raise ValueError('Legal updated graph has an unknown original source')
        build_cost = ledger_cost(folder / 'inference')
        probes = []
        for key in [prefix[i] for i in (0, 23, 46)] + [suffix[i] for i in (0, 23, 46)]:
            source = documents[key][len(documents[key]) // 2]
            expected = make_custom_chunk_id(key, source['content'])
            raw = await rag.aquery_data(source['content'], QueryParam(mode='naive', top_k=16, chunk_top_k=16, enable_rerank=False, max_total_tokens=4000))
            found = [row['chunk_id'] for row in raw.get('data', {}).get('chunks', [])]
            probes.append({'document_id': key, 'partition': 'prefix' if key in prefix else 'append', 'expected': expected,
                           'retrieved_ids': found, 'hit': expected in found, 'native_status': raw.get('status')})
        write_json(folder / 'completed.json', {'source_chunks_verified': len(chunks), 'entities': len(graph),
                   'relations': graph.number_of_edges(), 'unknown_sources': 0, 'build_cost_before_probes': build_cost,
                   'probe_results': probes, 'all_probes_passed': all(row['hit'] for row in probes), 'completed_at': now()})
        write_json(folder / 'cost_comparison.json', comparison(folder, spec))
        return publish(folder, rows)
    finally:
        await rag.finalize_storages()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'advance'))
    parser.add_argument('--limit', type=int, default=4)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('Use a positive bounded batch limit')
    folder, _, rows = prepare()
    with closing(sqlite3.connect(folder / 'runner_lease.sqlite', timeout=0)) as lease:
        lease.execute('BEGIN EXCLUSIVE')
        result = publish(folder, rows) if args.command == 'prepare' else asyncio.run(advance(args.limit))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
