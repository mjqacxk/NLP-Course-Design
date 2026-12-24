"""Explicitly approved, bounded recovery of network-only failed cached components."""

import argparse
import asyncio
import json
from pathlib import Path

from backend.config import ROOT
from backend.embedding import ModelUnavailable
from research.hotpot_model_pilot import execute, now, read, validate
from research.public_benchmark import sha256, write_json
from research.stage5_experiments import run_lock

NETWORK_ERRORS = {'ConnectError', 'ConnectTimeout', 'ReadTimeout', 'WriteTimeout', 'ReadError', 'WriteError',
                  'CloseError', 'RemoteProtocolError', 'PoolTimeout'}


def recover(folder):
    folder = Path(folder)
    grant = read(folder / 'network_recovery_authorization.json') if (folder / 'network_recovery_authorization.json').exists() else {}
    plan = read(folder / 'plan.json')
    if (grant.get('approved') is not True or grant.get('plan_hash') != plan['plan_hash']
            or grant.get('max_extra_attempts') != 12 or grant.get('max_rounds_per_component') != 1):
        raise ModelUnavailable('New network recovery rule has not been approved')
    history_path = folder / 'network_recovery_history.json'
    history = read(history_path) if history_path.exists() else []
    if sum(row['extra_attempts_reserved'] for row in history) + 2 > grant['max_extra_attempts']:
        raise ModelUnavailable('Additional network recovery allowance exhausted')
    errors = [(path, read(path)) for path in (folder / 'tasks').glob('*.json')
              if read(path).get('status') not in {'success', 'terminal_failure'}]
    if len(errors) != 1 or errors[0][1].get('status') != 'error':
        raise ModelUnavailable('Unknown or multiple components need manual reconciliation')
    path, error = errors[0]
    key = error['id']
    if any(row['component'] == key for row in history):
        raise ModelUnavailable('This component already used its one recovery round')
    requests = [(p, read(p)) for p in (folder / 'requests').glob('*.json')]
    matched = [(p, row) for p, row in requests if row.get('operation_id') == 'live-' + key]
    if len(matched) != 2 or any(row.get('error') not in NETWORK_ERRORS or row.get('response_json') is not None for _, row in matched):
        raise ModelUnavailable('Only two-attempt network failures may be recovered; quality/format failures are excluded')
    target = folder / 'recovery' / f'network-round-{len(history)+1}-{path.name}'
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ModelUnavailable('Recovery receipt already exists')
    receipt = {'component': key, 'extra_attempts_reserved': 2, 'reserved_at': now(),
               'original_task_sha256': sha256(path), 'original_request_sha256': {p.name: sha256(p) for p, _ in matched},
               'unknown_usage_reservations_released': False, 'original_task_archive': target.relative_to(folder).as_posix()}
    write_json(history_path, history + [receipt])
    path.rename(target)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
        parser.error('Exact pilot ID required')
    folder = ROOT / 'data/hotpot_model_pilots' / args.id
    validate(ROOT, folder)
    while True:
        try:
            with run_lock(folder):
                asyncio.run(execute(ROOT, folder))
            return
        except Exception as error:
            try:
                receipt = recover(folder)
            except ModelUnavailable:
                raise error
            print(json.dumps({'bounded_network_recovery': receipt['component'], 'extra_attempts_reserved': 2}), flush=True)


if __name__ == '__main__':
    main()
