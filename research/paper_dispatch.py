"""Read-only, dependency-aware dispatch for the frozen paper task board."""

import argparse
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

from research.paper_local_study import ABLATIONS, BASELINES, DOMAINS
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig')) if Path(path).exists() else {}


def dependencies(body):
    return [content_hash({'kind': 'answer', 'domain': body['domain'], 'question_id': body['question_id'],
                          'design': body['design'], 'method': method}) for method in (body['method'], body['baseline'])]


def plan(root=ROOT, *, limit=8):
    root = Path(root)
    if not 1 <= limit <= 125:
        raise ValueError('A paper component must contain between1 and125 new task slots')
    pointer = read(root / 'research/completion/paper_study_pointer.json')
    if not re.fullmatch('[0-9a-f]{24}', pointer.get('id', '')):
        raise ValueError('Invalid frozen paper-study identity')
    folder = root / 'data/reproduction_local/paper_studies' / pointer['id']
    protocol = read(folder / 'protocol.json')
    if protocol.get('id') != pointer['id'] or content_hash(protocol.get('spec', {}))[:24] != pointer['id']:
        raise ValueError('Paper dispatch protocol identity differs')
    if any(sha256(root / name) != expected for name, expected in protocol['spec']['code_sha256'].items()):
        raise ValueError('Paper dispatch refuses changed frozen implementation')
    with closing(sqlite3.connect((folder / 'tasks.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        rows = [{'id': key, 'state': state, **json.loads(body)} for key, state, body in db.execute('SELECT id,state,body FROM tasks ORDER BY id')]
    if len(rows) != 17500 or len({row['id'] for row in rows}) != 17500:
        raise ValueError('The complete17500-slot task board is required')
    terminal = {row['id'] for row in rows if row['state'] in ('completed', 'failed')}
    pending = [row for row in rows if row['state'] == 'pending']
    if len(terminal) + len(pending) != len(rows):
        raise ValueError('Unknown paper task state must be reconciled before dispatch')
    qstatus = read(root / 'research/completion/paper_questions_status.json')
    ready = {}
    for domain in DOMAINS:
        indexes = [read(root / 'research/completion' / name) for name in (
            f'public_index_{domain}_graph.json', f'public_index_{domain}_dense.json', f'graphrag_public_{domain}.json')]
        ready[domain] = bool(qstatus.get('domains', {}).get(domain, {}).get('complete')
                             and all(row.get('complete') for row in indexes)
                             and indexes[0].get('id') == indexes[1].get('id'))
    selected = None
    extensions = read(root / 'research/completion/queue_extensions.json')
    secondary = read(root / 'research/completion/secondary_reader_preflight.json')
    if extensions.get('secondary_reader_preflight_enabled') and secondary.get('state') == 'prepared':
        selected = {'command': 'secondary_preflight', 'domain': 'mix', 'design': 'native', 'method': 'secondary_reader',
                    'environment': 'main', 'model': 'secondary', 'limit': 6}
    # Finish common-model work in each ready domain before changing GPU models.
    for domain in ('mix', 'agriculture', 'cs', 'legal'):
        if selected:
            break
        if not ready[domain]:
            continue
        for design in ('native', 'controlled'):
            for method in BASELINES + (ABLATIONS if design == 'native' else ()):
                candidates = [row for row in pending if row['kind'] == 'answer' and row['domain'] == domain
                              and row['design'] == design and row['method'] == method]
                if not candidates or method == 'rq_rag':
                    continue
                selected = {'command': 'answers', 'domain': domain, 'design': design, 'method': method,
                            'environment': 'graphrag' if method == 'graphrag' else 'main', 'model': 'primary'}
                break
            if selected:
                break
        if not selected:
            eligible = [row for row in pending if row['kind'] == 'judge' and row['domain'] == domain
                        and all(key in terminal for key in dependencies(row))]
            if eligible:
                selected = {'command': 'judges', 'domain': domain, 'design': eligible[0]['design'],
                            'method': 'naive', 'environment': 'main', 'model': 'primary'}
        if selected:
            break
    if not selected and all(ready.values()):
        rq = [row for row in pending if row['kind'] == 'answer' and row['design'] == 'native' and row['method'] == 'rq_rag']
        if rq:
            selected = {'command': 'answers', 'domain': rq[0]['domain'], 'design': 'native', 'method': 'rq_rag',
                        'environment': 'rq', 'model': 'rq'}
        else:
            rq = [row for row in pending if row['kind'] == 'answer' and row['design'] == 'controlled' and row['method'] == 'rq_rag']
            if rq:
                selected = {'command': 'answers', 'domain': rq[0]['domain'], 'design': 'controlled', 'method': 'rq_rag',
                            'environment': 'main', 'model': 'primary'}
    legal = read(root / 'research/completion/legal_incremental_status.json')
    legal_pending = bool(extensions.get('legal_incremental_enabled') and not legal.get('complete'))
    if not selected and not pending and legal_pending and all(ready.values()):
        selected = {'command': 'legal_advance', 'domain': 'legal', 'design': 'native', 'method': 'legal_incremental',
                    'environment': 'main', 'model': 'primary', 'limit': 4}
    return {'study_id': pointer['id'], 'planned_tasks': len(rows), 'finished_tasks': len(terminal), 'ready_domains': ready,
            'formal_tasks_complete': not pending, 'legal_update_complete': bool(legal.get('complete')),
            'complete': not pending and not legal_pending, 'action': {'limit': limit, **selected} if selected else None,
            'waiting_for_indexes': not all(ready.values()), 'local_compute_only': True, 'paid_api_requests': 0,
            'checked_at': now(), 'dispatch_source_sha256': sha256(Path(__file__))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=8)
    args = parser.parse_args()
    result = plan(limit=args.limit)
    write_json(ROOT / 'research/completion/paper_dispatch_status.json', result)
    print(json.dumps(result, ensure_ascii=False))
