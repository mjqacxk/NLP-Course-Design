"""Recompute real local preflight evidence and restore without any network call."""

import asyncio
import json
import shutil
import statistics
import time
from pathlib import Path

import httpx

from research.local_reproduction_client_v2 import LocalModelSession
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.reproduction_preflight import CAPS, SharedGraph
from research.rq_local_run import NativeSession


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


async def audit():
    from lightrag import QueryParam
    pointer = read(ROOT / 'research/completion/preflight_pointer.json')
    parent = ROOT / pointer['folder']
    quality = read(ROOT / 'research/completion/preflight_audit.json')
    profile_pointer = read(ROOT / 'research/completion/query_profile_pointer.json')
    profile = ROOT / profile_pointer['folder']
    status = read(ROOT / 'research/completion/rq_local_status.json')
    if not (quality['complete'] and quality['valid_format_and_citation_identity'] == 25 and status.get('format_preflight_passed')):
        raise ValueError('Real preflight is incomplete')
    attempts = []

    def offline(request):
        attempts.append(str(request.url))
        raise RuntimeError('Recovery verification must not issue a network request')

    transport = httpx.MockTransport(offline)
    client = LocalModelSession(parent / 'inference', caps=CAPS, transport=transport)
    before = client.stats()
    replayed = 0
    for path in (parent / 'inference/requests').glob('*.json'):
        receipt = read(path)
        client.request(receipt['endpoint'], receipt['request_json'], receipt['kind'],
                       output_reserve=receipt['request_json'].get('max_tokens', 0))
        replayed += 1
    original_hashes = {p.name: sha256(p) for p in (parent / 'graph/shared200').glob('*') if p.is_file()}
    scratch = ROOT / 'tmp' / ('m2-restored-' + str(time.time_ns()))
    shutil.copytree(parent / 'graph', scratch / 'graph')
    shared = SharedGraph(scratch, client, read(parent / 'documents.json'))
    question = read(parent / 'questions.json')[0]
    try:
        rag = await shared.get()
        retrieval = await rag.aquery_data(question['question'], QueryParam(mode='hybrid', enable_rerank=False,
                       **read(profile / 'protocol.json')['spec']['mode_budget']))
    finally:
        await shared.close()
    expected = read(profile / 'queries' / (question['id'] + '-hybrid.json'))['retrieval']
    actual_ids = [row['chunk_id'] for row in retrieval.get('data', {}).get('chunks', [])]
    if not actual_ids or actual_ids != [row['chunk_id'] for row in expected['data']['chunks']]:
        raise ValueError('Restored official retrieval evidence differs')
    if original_hashes != {p.name: sha256(p) for p in (parent / 'graph/shared200').glob('*') if p.is_file()}:
        raise ValueError('Original preflight graph changed during restore verification')
    rq_folder = ROOT / 'data/reproduction_local' / ('rq-' + status['id']) / 'inference'
    rq_caps = read(rq_folder / 'caps.json')
    rq_session = NativeSession(rq_folder, max_requests=rq_caps['requests'],
                               output_cap=rq_caps['output_tokens'] // rq_caps['requests'], transport=transport)
    rq_replayed = 0
    for path in (rq_folder / 'requests').glob('*.json'):
        body = read(path)['request_json']
        rq_session.invoke(body['prompt'], body['n_predict'], temperature=body['temperature'])
        rq_replayed += 1
    if attempts or client.stats() != before:
        raise ValueError('Recovery repeated a request or changed its budget')
    roots = [parent,
             ROOT / 'data/reproduction_local/public_indexes' / read(ROOT / 'research/completion/representative_status.json')['id'],
             ROOT / 'data/reproduction_local' / ('graphrag-' + read(ROOT / 'research/completion/graphrag_local_status.json')['id']),
             ROOT / 'data/reproduction_local/rq-94e21ba1adc93ad30ae38b78', rq_folder.parent]
    receipts = {}
    for folder in roots:
        for path in folder.rglob('requests/*.json'):
            receipts[sha256(path)] = read(path)
    by_kind = {}
    for row in receipts.values():
        kind = row.get('kind', 'rq_llm')
        values = by_kind.setdefault(kind, {'requests': 0, 'input_tokens': 0, 'output_tokens': 0, 'elapsed_s': []})
        response = row['response_json']
        usage = response.get('usage', {})
        values['requests'] += 1
        values['input_tokens'] += usage.get('prompt_tokens', response.get('tokens_evaluated', 0))
        values['output_tokens'] += usage.get('completion_tokens', response.get('tokens_predicted', 0))
        values['elapsed_s'].append(row['elapsed_s'])
    for values in by_kind.values():
        latencies = sorted(values.pop('elapsed_s'))
        values.update(total_request_wall_s=sum(latencies), median_s=statistics.median(latencies),
                      p95_s=latencies[min(len(latencies) - 1, int(len(latencies) * .95))])
    report = {'state': 'passed', 'local_execution_ready': True, 'development_only': True,
              'shared_sources': quality['original_chunks_verified'], 'entities': quality['entities'], 'relations': quality['relations'],
              'mode_source_records': 25, 'answer_format_and_citation_valid': 25,
              'rq_path_format_rate': status['path_format_rate'], 'rq_selected_valid_answers': status['selected_valid_answers'],
              'restored_hybrid_chunks': actual_ids, 'restored_native_query_evidence_equal': True,
              'replayed_primary_receipts': replayed, 'replayed_rq_receipts': rq_replayed,
              'recovery_network_attempts': len(attempts), 'recovery_extra_requests': 0, 'original_graph_unchanged': True,
              'deduplicated_receipts': len(receipts), 'accounting': by_kind,
              'accounting_scope': 'actual preflight parent, representative12, GraphRAG8, both RQ cap runs; copied receipt files counted once by SHA256; excludes old synthetic connectivity probe',
              'paid_api_requests': 0, 'strict_numeric_reproduction_complete': False, 'independent_effect_confirmed': False,
              'checked_at': now()}
    write_json(ROOT / 'research/completion/local_preflight_validation.json', report)
    return report


if __name__ == '__main__':
    print(json.dumps(asyncio.run(audit()), ensure_ascii=False))
