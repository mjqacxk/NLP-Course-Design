"""Read-only receipt and reservation accounting for the M1–M6 local route."""

import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path

from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def study_roots(root):
    completion = root / 'research/completion'
    folders = set()
    pointers = ['preflight_pointer.json', 'development_selector_pointer.json', 'validation_study_pointer.json',
                'paper_questions_pointer.json', 'paper_study_pointer.json', 'legal_incremental_pointer.json',
                'secondary_reader_preflight_pointer.json', 'course_review_pointer.json']
    pointers += [p.name for pattern in ('graphrag_public_*_pointer.json', 'confirmation_*_study_pointer.json')
                 for p in completion.glob(pattern)]
    for name in pointers:
        if (completion / name).exists():
            folders.add(root / read(completion / name)['folder'])
    for name, prefix in [('representative_status.json', 'public_indexes/'), ('graphrag_local_status.json', 'graphrag-')]:
        if (completion / name).exists():
            folders.add(root / 'data/reproduction_local' / (prefix + read(completion / name)['id']))
    for path in completion.glob('public_index_*_graph.json'):
        folders.add(root / 'data/reproduction_local/public_indexes' / read(path)['id'])
    parent = completion / 'validation_normalization_parent.json'
    if parent.exists():
        folders.add(root / read(parent)['parent_folder'])
    # Both real RQ preflights are part of the reported native-route cost.
    folders.update(root / 'data/reproduction_local' / name for name in
                   ('rq-94e21ba1adc93ad30ae38b78', 'rq-cdae21fe2c9383c4e1a202f8'))
    isolated = (root / 'data/reproduction_local').resolve()
    if any(not folder.resolve().is_relative_to(isolated) for folder in folders):
        raise ValueError('A study pointer escapes the isolated local research area')
    return sorted(folders)


def ledger_rows(folder):
    path = folder / 'ledger.sqlite'
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=5)) as db:
        return db.execute('SELECT id,kind,state,input_reserve,output_reserve,receipt_sha256 FROM requests ORDER BY id').fetchall()


def collect(folders, root):
    receipts = {}
    pending = []
    ledgers = []
    observed_rows = 0
    for study in folders:
        for database in sorted(study.rglob('ledger.sqlite')):
            folder = database.parent
            # These are forensic copies of earlier ledger states, not new calls.
            if 'interruption_recovery' in folder.relative_to(study).parts:
                continue
            rows = ledger_rows(folder)
            caps = read(folder / 'caps.json')
            charged_input = sum(row[3] for row in rows)
            charged_output = sum(row[4] for row in rows)
            if (len(rows) > caps['requests'] or charged_input > caps['input_tokens'] or charged_output > caps['output_tokens']):
                raise ValueError('A persistent local ledger exceeds its original cap')
            ledgers.append({'path': database.relative_to(root).as_posix(), 'rows': len(rows),
                            'states': dict(Counter(row[2] for row in rows)), 'input_tokens_charged': charged_input,
                            'output_tokens_charged': charged_output, 'caps': caps, 'row_snapshot_sha256': content_hash(rows)})
            for key, kind, state, inputs, outputs, expected in rows:
                observed_rows += 1
                receipt = folder / 'requests' / (key + '.json')
                if state != 'success':
                    pending.append({'ledger': database.relative_to(root).as_posix(), 'id': key, 'kind': kind,
                                    'state': state, 'input_tokens_reserved': inputs, 'output_tokens_reserved': outputs})
                    continue
                if sha256(receipt) != expected:
                    raise ValueError('A successful local receipt differs from its ledger')
                row = read(receipt)
                if row['id'] != key or content_hash([row['endpoint'], row['request_json']]) != key or row['paid_api']:
                    raise ValueError('A local request identity or execution destination differs')
                if not row['endpoint'].startswith(('http://127.0.0.1:8777/', 'http://127.0.0.1:8779/', 'http://127.0.0.1:8780/')):
                    raise ValueError('A selected request used an unplanned model endpoint')
                usage = row['response_json']['usage']
                if (inputs, outputs) != (usage['prompt_tokens'], usage.get('completion_tokens', 0)):
                    raise ValueError('Actual local usage differs from the durable charged tokens')
                receipts.setdefault(expected, {'kind': row['kind'], 'input_tokens': inputs, 'output_tokens': outputs,
                                    'elapsed_s': row['elapsed_s'], 'receipt': receipt.relative_to(root).as_posix()})
        for receipt in sorted(study.rglob('requests/*.json')):
            native_folder = receipt.parent.parent
            if (native_folder / 'ledger.sqlite').exists():
                continue
            observed_rows += 1
            row = read(receipt)
            if row['state'] != 'success':
                pending.append({'receipt': receipt.relative_to(root).as_posix(), 'kind': 'rq_llm', 'state': row['state'],
                                'input_tokens_reserved': row['input_tokens_reserved'], 'output_tokens_reserved': row['output_tokens_reserved']})
                continue
            expected = sha256(receipt)
            component = native_folder / 'components' / receipt.name
            if (read(component)['receipt_sha256'] != expected or content_hash(row['request_json']) != row['id']
                    or row['paid_api'] or row['endpoint'] != 'http://127.0.0.1:8776/completion'):
                raise ValueError('An original RQ response differs from its verified component')
            response = row['response_json']
            receipts.setdefault(expected, {'kind': 'rq_llm', 'input_tokens': response['tokens_evaluated'],
                'output_tokens': response['tokens_predicted'], 'elapsed_s': row['elapsed_s'],
                'receipt': receipt.relative_to(root).as_posix()})
    groups = defaultdict(lambda: {'requests': 0, 'input_tokens': 0, 'output_tokens': 0, 'observed_request_wall_s': 0.})
    for row in receipts.values():
        group = groups[row['kind']]
        group['requests'] += 1
        group['input_tokens'] += row['input_tokens']
        group['output_tokens'] += row['output_tokens']
        group['observed_request_wall_s'] += row['elapsed_s']
    return {'studies': [folder.relative_to(root).as_posix() for folder in folders], 'ledgers': ledgers,
            'observed_ledger_and_native_rows': observed_rows, 'unique_successful_requests': len(receipts),
            'duplicate_successful_receipt_copies': observed_rows - len(pending) - len(receipts),
            'known_usage_by_model_role': dict(groups), 'reservations_and_failures': pending,
            'reserved_input_tokens': sum(row['input_tokens_reserved'] for row in pending),
            'reserved_output_tokens': sum(row['output_tokens_reserved'] for row in pending),
            'verified_receipt_paths_by_sha256': {digest: row['receipt'] for digest, row in receipts.items()},
            'scope': 'Pinned M1–M6 route, both RQ caps, full indexes, exposed development and validation. Older unrelated component studies and connectivity probes have their own reports.',
            'latency_scope': 'Observed wall time includes recorded sleep and interruption delays; not active GPU time',
            'snapshot_scope': 'Each ledger has its own consistent read transaction while the serialized queue may advance',
            'electricity_cost_measured': False, 'paid_api_requests': 0, 'paid_api_cost_usd': 0,
            'new_model_requests': 0, 'checked_at': now()}


if __name__ == '__main__':
    report = collect(study_roots(ROOT), ROOT)
    report['source_sha256'] = sha256(Path(__file__))
    write_json(ROOT / 'research/completion/local_execution_accounting.json', report)
    print(json.dumps({key: report[key] for key in ('unique_successful_requests', 'duplicate_successful_receipt_copies',
          'known_usage_by_model_role', 'reserved_input_tokens', 'reserved_output_tokens', 'paid_api_requests')}, ensure_ascii=False))
