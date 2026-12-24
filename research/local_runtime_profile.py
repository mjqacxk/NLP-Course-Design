"""Verify a bounded summary profile by replaying every completed real prefix."""

import argparse
import asyncio
import json
import shutil
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import httpx
import networkx as nx

from research.local_graph_runtime import make_rag
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.real_vector_replay import RealVectorReplay

SUMMARY_CONTEXT = 4000


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def graph_semantics(path):
    graph = nx.read_graphml(path)

    def attributes(data):
        return {key: sorted(value.split('<SEP>')) if key in ('source_id', 'file_path') else value
                for key, value in data.items() if key != 'created_at'}

    return {'nodes': {str(key): attributes(data) for key, data in graph.nodes(data=True)},
            'edges': {tuple(sorted((str(a), str(b)))): attributes(data) for a, b, data in graph.edges(data=True)}}


def completed_inputs(folder, kind):
    from lightrag.utils_pipeline import make_custom_chunk_id

    groups = []
    if kind == 'validation':
        committed = {read(path)['document_id'] for path in (folder / 'graph_done').glob('*.json')}
        for row in read(folder / 'documents.json'):
            if row['document_id'] in committed:
                groups.append({'document_id': row['document_id'], 'full_text': row['text'], 'chunks': [row['text']]})
    else:
        committed = {tuple(read(path)['chunk_ids']) for path in (folder / 'graph_batches').glob('*.json')}
        documents = defaultdict(list)
        for row in read(folder / 'sources.json'):
            documents[row['document_id']].append(row)
        for ident, rows in documents.items():
            for start in range(0, len(rows), 4):
                batch = rows[start:start + 4]
                ids = tuple(make_custom_chunk_id(ident, row['content']) for row in batch)
                if ids in committed:
                    source = ROOT / rows[0]['path']
                    if sha256(source) != rows[0]['sha256']:
                        raise ValueError('Original public source changed')
                    groups.append({'document_id': ident, 'full_text': source.read_text('utf-8'), 'chunks': [row['content'] for row in batch]})
    return groups


def capture():
    state = read(ROOT / 'research/completion/local_scheduler.json')
    if state['state'] != 'stopped_at_component_boundary':
        raise ValueError('Wait for the verified controller component boundary before capturing a profile')
    scopes = []
    for path in sorted((ROOT / 'research/completion').glob('public_index_*_graph.json')):
        value = read(path)
        if value.get('indexed_chunks'):
            scopes.append(('public_' + value['domain'], ROOT / 'data/reproduction_local/public_indexes' / value['id'], 'pub_' + value['id'][:12], 'public'))
    pointer = read(ROOT / 'research/completion/validation_study_pointer.json')
    scopes.append(('validation', ROOT / pointer['folder'], 'shared200', 'validation'))
    captures = []
    for name, original, workspace, kind in scopes:
        groups = completed_inputs(original, kind)
        reference = original / 'graph' / workspace
        hashes = {str(path.relative_to(original)): sha256(path) for path in reference.glob('*') if path.is_file()}
        with closing(sqlite3.connect((original / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
            if any(state != 'success' for state, in db.execute('SELECT DISTINCT state FROM requests')):
                raise ValueError('Failed or uncertain original component must be reconciled before profile replay')
            requests = list(db.execute('SELECT id,receipt_sha256 FROM requests'))
        spec = {'name': name, 'original': original.relative_to(ROOT).as_posix(), 'workspace': workspace,
                'input_groups_sha256': content_hash(groups), 'source_graph_hashes': hashes,
                'original_receipts_sha256': content_hash(requests), 'summary_context_size': SUMMARY_CONTEXT,
                'source_sha256': sha256(Path(__file__)), 'graph_factory_sha256': sha256(ROOT / 'research/local_graph_runtime.py'),
                'vector_replay_sha256': sha256(ROOT / 'research/real_vector_replay.py')}
        ident = content_hash(spec)[:24]
        target = ROOT / 'data/reproduction_local/runtime_profile_replays' / ident
        if not (target / 'capture.json').exists():
            target.mkdir(parents=True, exist_ok=True)
            write_json(target / 'inputs.json', groups)
            shutil.copytree(reference, target / 'reference_graph', dirs_exist_ok=True)
            shutil.copytree(original / 'inference/requests', target / 'inference/requests', dirs_exist_ok=True)
            shutil.copyfile(original / 'inference/caps.json', target / 'inference/caps.json')
            with closing(sqlite3.connect((original / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as source, closing(sqlite3.connect(target / 'inference/ledger.sqlite')) as destination:
                source.backup(destination)
            if any(sha256(original / name) != expected for name, expected in hashes.items()):
                raise ValueError('Original graph changed during the supposedly idle capture')
            for key, digest in requests:
                if sha256(target / 'inference/requests' / (key + '.json')) != digest:
                    raise ValueError('Copied real receipt differs from its original persistent ledger')
            write_json(target / 'capture.json', {'id': ident, 'spec': spec, 'captured_at': now()})
        captures.append({'name': name, 'folder': target.relative_to(ROOT).as_posix(), 'groups': len(groups),
                         'chunks': sum(len(row['chunks']) for row in groups)})
    write_json(ROOT / 'research/completion/runtime_profile_replay_pointer.json', {'captures': captures, 'created_at': now()})
    return captures


async def replay_one(item):
    folder = ROOT / item['folder']
    capture_record = read(folder / 'capture.json')
    if (capture_record['spec']['source_sha256'] != sha256(Path(__file__))
            or capture_record['spec']['graph_factory_sha256'] != sha256(ROOT / 'research/local_graph_runtime.py')
            or capture_record['spec']['vector_replay_sha256'] != sha256(ROOT / 'research/real_vector_replay.py')):
        raise ValueError('Frozen runtime replay implementation changed')
    if (folder / 'passed.json').exists():
        return read(folder / 'passed.json')
    attempts = []

    def no_network(request):
        attempts.append(str(request.url))
        raise RuntimeError('Profile replay requires an original real receipt; new inference is forbidden')

    client = RealVectorReplay(folder / 'inference', caps=read(folder / 'inference/caps.json'), transport=httpx.MockTransport(no_network))
    before = client.stats()
    rag = make_rag(folder / 'replayed_graph', capture_record['spec']['workspace'], client)
    await rag.initialize_storages()
    try:
        for index, group in enumerate(read(folder / 'inputs.json')):
            await rag.ainsert_custom_chunks(group['full_text'], group['chunks'], doc_id=group['document_id'])
            print(json.dumps({'scope': item['name'], 'replayed_groups': index + 1, 'groups': item['groups'], 'new_network_attempts': len(attempts)}), flush=True)
    finally:
        await rag.finalize_storages()
    path = folder / 'replayed_graph' / capture_record['spec']['workspace']
    same_graph = graph_semantics(folder / 'reference_graph/graph_chunk_entity_relation.graphml') == graph_semantics(path / 'graph_chunk_entity_relation.graphml')
    a, b = read(folder / 'reference_graph/kv_store_text_chunks.json'), read(path / 'kv_store_text_chunks.json')
    same_chunks = set(a) == set(b) and all(a[key]['content'] == b[key]['content'] and a[key]['full_doc_id'] == b[key]['full_doc_id'] for key in a)
    result = {'name': item['name'], 'capture_id': folder.name, 'summary_context_size': SUMMARY_CONTEXT,
              'completed_groups': item['groups'], 'completed_chunks': item['chunks'], 'graph_semantics_equal': same_graph,
              'original_chunk_identity_equal': same_chunks, 'persistent_budget_equal': before == client.stats(),
              'embedding_replay': 'actual per-text response rows, locally regrouped; no synthetic API receipts',
              'replayed_vector_rows': len(client.embedding_provenance),
              'duplicate_real_vector_max_abs_difference': client.duplicate_vector_max_abs_difference,
              'new_network_attempts': len(attempts), 'new_model_requests': 0,
              'passed': same_graph and same_chunks and before == client.stats() and not attempts, 'checked_at': now()}
    write_json(folder / 'replay_result.json', result)
    write_json(folder / 'replayed_vector_provenance.json', client.embedding_provenance)
    if not result['passed']:
        raise ValueError('The bounded profile did not reproduce every completed original graph/chunk; retain differences before continuing')
    write_json(folder / 'passed.json', result)
    return result


async def replay():
    items = read(ROOT / 'research/completion/runtime_profile_replay_pointer.json')['captures']
    results = [await replay_one(item) for item in items]
    report = {'passed': bool(results) and all(row['passed'] for row in results), 'scopes': results,
              'summary_context_size': SUMMARY_CONTEXT, 'server_context_tokens': 8192,
              'new_model_requests': 0, 'paid_api_requests': 0, 'checked_at': now()}
    write_json(ROOT / 'research/completion/runtime_profile_replay_validation.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('capture', 'replay'))
    args = parser.parse_args()
    result = capture() if args.command == 'capture' else asyncio.run(replay())
    print(json.dumps(result, ensure_ascii=False))
