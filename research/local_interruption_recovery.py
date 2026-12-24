"""Explicitly retain a killed local reservation before one bounded recovery."""

import argparse
import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def retire_interrupted_embedding(folder, key, *, reason, archive_root):
    return retire_interrupted_request(folder, key, kind='embedding', reason=reason, archive_root=archive_root)


def retire_interrupted_request(folder, key, *, kind, reason, archive_root):
    folder, archive_root = Path(folder), Path(archive_root)
    if kind not in ('llm', 'embedding'):
        raise ValueError('A local LLM or embedding request kind is required')
    if not reason.strip():
        raise ValueError('A verified process-interruption reason is required')
    audit_dir = folder / 'interruption_recovery'
    for path in audit_dir.glob('*.json'):
        if json.loads(path.read_text('utf-8')).get('original_request_id') == key:
            raise ValueError('One explicit recovery for this original request is already recorded; inspect a repeated interruption')
    path = folder / 'inference/requests' / (key + '.json')
    dbpath = folder / 'inference/ledger.sqlite'
    # This routine never reconciles a completed or partial receipt by guessing.
    # A receipt present at interruption needs its own exact response validation.
    if path.exists():
        raise ValueError('A receipt exists; verify it before changing an uncertain reservation')
    ident = content_hash([str(folder.resolve()), key, reason])[:24]
    target = archive_root / ident
    if target.exists():
        raise ValueError('An earlier incomplete recovery archive exists; inspect it before continuing')
    target.mkdir(parents=True)
    with closing(sqlite3.connect(dbpath, timeout=0)) as db:
        db.execute('BEGIN EXCLUSIVE')
        row = db.execute('SELECT kind,state,input_reserve,output_reserve,receipt_sha256 FROM requests WHERE id=?', (key,)).fetchone()
        if not row or row[0] != kind or row[1] != 'reserved' or row[4] is not None:
            raise ValueError('Only a receipt-less interrupted local ' + kind + ' reservation may be retired')
        before = db.execute('SELECT count(*),sum(input_reserve),sum(output_reserve) FROM requests').fetchone()
        shutil.copytree(folder / 'graph', target / 'graph')
        shutil.copyfile(folder / 'inference/caps.json', target / 'caps.json')
        # The worker is confirmed absent by the caller. Copy the durable DB
        # before the edit; retain its exact hash alongside the operation journal.
        shutil.copyfile(dbpath, target / 'ledger.before.sqlite')
        retired = 'interrupted-' + content_hash([key, ident])
        db.execute('UPDATE requests SET id=?,state=? WHERE id=?', (retired, 'interrupted_unknown', key))
        after = db.execute('SELECT count(*),sum(input_reserve),sum(output_reserve) FROM requests').fetchone()
        if before != after:
            raise ValueError('Interruption recovery must not release a single reserved token or request')
        db.commit()
    report = {'id': ident, 'original_request_id': key, 'retained_attempt_id': retired, 'kind': kind,
              'original_state': 'reserved', 'retained_state': 'interrupted_unknown',
              'input_tokens_still_charged': row[2], 'output_tokens_still_charged': row[3],
              'persistent_totals_before': list(before), 'persistent_totals_after': list(after),
              'reason': reason, 'original_receipt_present': False, 'synthetic_response_created': False,
              'retry_policy': 'one explicit local recovery allowed for this request; any newly issued attempt is separately charged under the unchanged caps',
              'previous_ledger_sha256': sha256(target / 'ledger.before.sqlite'),
              'archived_graph_files': {p.relative_to(target).as_posix(): sha256(p) for p in (target / 'graph').rglob('*') if p.is_file()},
              'archive': str(target.resolve()), 'new_model_requests': 0, 'paid_api_requests': 0, 'recorded_at': now()}
    write_json(audit_dir / (ident + '.json'), report)
    write_json(target / 'recovery.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--folder', required=True)
    parser.add_argument('--request', required=True)
    parser.add_argument('--reason', required=True)
    parser.add_argument('--kind', choices=('embedding', 'llm'), default='embedding')
    args = parser.parse_args()
    target = (ROOT / args.folder).resolve()
    if not target.is_relative_to((ROOT / 'data/reproduction_local').resolve()):
        parser.error('Only the isolated local reproduction workspace may be reconciled')
    value = retire_interrupted_request(target, args.request, kind=args.kind, reason=args.reason,
                                       archive_root=ROOT / 'data/reproduction_local/interruption_archives')
    print(json.dumps({key: value[key] for key in ('id', 'original_request_id', 'persistent_totals_after', 'new_model_requests')}, ensure_ascii=False))
