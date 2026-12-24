"""Verify actual native ablations on restored real data using cached model IO."""

import asyncio
import json
import shutil
import time
from pathlib import Path

import httpx

from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_retrieval import retrieve
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.reproduction_preflight import CAPS, SharedGraph


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


async def run():
    parent = ROOT / read(ROOT / 'research/completion/preflight_pointer.json')['folder']
    scratch = ROOT / 'tmp' / ('native-ablation-' + str(time.time_ns()))
    before = {p.name: sha256(p) for p in (parent / 'graph/shared200').glob('*') if p.is_file()}
    shutil.copytree(parent / 'graph', scratch / 'graph')
    requests = []

    def blocked(request):
        requests.append(str(request.url))
        raise RuntimeError('This real-index ablation verification must reuse existing successful model receipts')

    client = LocalModelSession(parent / 'inference', caps=CAPS, transport=httpx.MockTransport(blocked))
    budget_before = client.stats()
    shared = SharedGraph(scratch, client, read(parent / 'documents.json'))
    question = read(parent / 'questions.json')[0]['question']
    rows = {}
    try:
        rag = await shared.get()
        original_store = rag.text_chunks
        for variant in ('full', 'without_high', 'without_low', 'without_original'):
            raw = await retrieve(rag, question, variant)
            if rag.text_chunks is not original_store:
                raise ValueError('Ablation failed to restore the original text store')
            write_json(scratch / (variant + '.json'), raw)
            data = raw.get('data', {})
            rows[variant] = {'status': raw.get('status'), 'entities': len(data.get('entities', [])),
                             'relations': len(data.get('relationships', [])), 'chunks': len(data.get('chunks', [])),
                             'trace': raw['ablation_trace']}
            if not data.get('entities') and not data.get('relationships'):
                raise ValueError('No actual persisted graph evidence in ablation: ' + variant)
        if rows['without_original']['chunks'] or not rows['full']['chunks']:
            raise ValueError('Original source ablation was not applied')
    finally:
        await shared.close()
    if requests or budget_before != client.stats():
        raise ValueError('Ablation verification issued a new model request')
    if before != {p.name: sha256(p) for p in (parent / 'graph/shared200').glob('*') if p.is_file()}:
        raise ValueError('Original preflight storage changed')
    report = {'state': 'passed', 'variants': rows, 'official_core': 'LightRAG1.5.7',
              'actual_graph_restored': True, 'mock_model_outputs_used': False, 'new_model_requests': 0,
              'budget_unchanged': True, 'original_index_unchanged': True, 'scratch_folder': scratch.relative_to(ROOT).as_posix(),
              'scope': 'mechanism check on already-exposed real200-source graph, cached genuine model outputs; not a new scientific effectiveness test',
              'source_sha256': sha256(ROOT / 'research/paper_retrieval.py'), 'checked_at': now()}
    write_json(ROOT / 'research/completion/native_ablation_probe.json', report)
    return report


if __name__ == '__main__':
    print(json.dumps(asyncio.run(run()), ensure_ascii=False))
