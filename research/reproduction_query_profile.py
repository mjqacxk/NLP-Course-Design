"""Explicit native context allocation, retaining original default-profile results."""

import argparse
import asyncio
import json
from pathlib import Path

from backend.config import ROOT
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json
from research.reproduction_preflight import CAPS, SharedGraph


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


async def run():
    from lightrag import QueryParam
    pointer = read(ROOT / 'research/completion/preflight_pointer.json')
    parent = ROOT / pointer['folder']
    if len(list((parent / 'indexed').glob('*.json'))) != 200:
        raise ValueError('Wait for actual200-source graph completion')
    spec = {'parent_protocol_sha256': sha256(parent / 'protocol.json'), 'parent_id': parent.name,
            'mode_budget': {'max_entity_tokens': 800, 'max_relation_tokens': 800, 'max_total_tokens': 4000, 'top_k': 10, 'chunk_top_k': 8},
            'reason': 'Reserve original evidence room for8k local model; default profile has2 graph-only outcomes, both retained',
            'code_sha256': {name: sha256(ROOT / name) for name in ('research/reproduction_query_profile.py', 'research/local_reproduction_client_v2.py')}}
    ident = content_hash(spec)[:24]
    folder = parent / 'query_profiles' / ident
    if not (folder / 'protocol.json').exists():
        write_json(folder / 'protocol.json', {'id': ident, 'spec': spec, 'frozen_at': now()})
    elif read(folder / 'protocol.json')['spec'] != spec:
        raise ValueError('Query profile changed')
    client = LocalModelSession(parent / 'inference', caps=CAPS)
    shared = SharedGraph(parent, client, read(parent / 'documents.json'))
    rag = await shared.get()
    rows = []
    try:
        for question in read(parent / 'questions.json'):
            for mode in ('naive', 'local', 'global', 'hybrid', 'mix'):
                path = folder / 'queries' / (question['id'] + '-' + mode + '.json')
                if not path.exists():
                    value = await rag.aquery_data(question['question'], QueryParam(mode=mode, enable_rerank=False, **spec['mode_budget']))
                    write_json(path, {'question': question, 'mode': mode, 'retrieval': value, 'recorded_at': now()})
                rows.append(read(path))
    finally:
        await shared.close()
    report = {'id': ident, 'parent_id': parent.name, 'checked_at': now(), 'complete': len(rows) == 25,
              'native_retrieval_successes': sum(row['retrieval'].get('status') == 'success' for row in rows),
              'with_original_chunks': sum(bool(row['retrieval'].get('data', {}).get('chunks')) for row in rows),
              'mode_budget': spec['mode_budget'], 'paid_api_requests': 0, 'usage': client.stats()}
    write_json(folder / 'summary.json', report)
    write_json(ROOT / 'research/completion/query_profile_pointer.json', {'id': ident, 'parent_id': parent.name, 'folder': folder.relative_to(ROOT).as_posix()})
    write_json(ROOT / 'research/completion/query_profile_status.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(asyncio.run(run()), ensure_ascii=False))


if __name__ == '__main__':
    main()
