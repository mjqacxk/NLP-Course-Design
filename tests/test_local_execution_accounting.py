import json
import sqlite3

import pytest

from research.local_execution_accounting import collect
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import write_json


def test_copied_receipts_count_once_and_unknown_reservations_stay_charged(tmp_path):
    endpoint = 'http://127.0.0.1:8777/v1/chat/completions'
    body = {'model': '[FIXTURE]'}
    key = content_hash([endpoint, body])
    receipt = {'id': key, 'endpoint': endpoint, 'request_json': body, 'paid_api': False,
               'response_json': {'usage': {'prompt_tokens': 100, 'completion_tokens': 20}}, 'kind': 'llm', 'elapsed_s': 1.5}
    folders = [tmp_path / 'original', tmp_path / 'resumed']
    for folder in folders:
        bank = folder / 'inference'
        path = bank / 'requests' / (key + '.json')
        write_json(path, receipt)
        write_json(bank / 'caps.json', {'requests': 10, 'input_tokens': 100000, 'output_tokens': 20000})
        with sqlite3.connect(bank / 'ledger.sqlite') as db:
            db.execute('CREATE TABLE requests(id TEXT,kind TEXT,state TEXT,input_reserve INT,output_reserve INT,receipt_sha256 TEXT)')
            db.execute('INSERT INTO requests VALUES (?,?,?,?,?,?)', (key, 'llm', 'success', 100, 20, sha256(path)))
    with sqlite3.connect(folders[1] / 'inference/ledger.sqlite') as db:
        db.execute('INSERT INTO requests VALUES (?,?,?,?,?,NULL)', ('interrupted-fixture', 'llm', 'interrupted_unknown', 8192, 3072))
    report = collect(folders, tmp_path)
    assert report['unique_successful_requests'] == 1 and report['duplicate_successful_receipt_copies'] == 1
    assert report['reserved_input_tokens'] == 8192 and report['reserved_output_tokens'] == 3072
    assert report['known_usage_by_model_role']['llm']['input_tokens'] == 100
    assert report['new_model_requests'] == 0
    corrupted = folders[0] / 'inference/requests' / (key + '.json')
    corrupted.write_text(json.dumps({'forged': True}), encoding='utf-8')
    with pytest.raises(ValueError, match='differs from its ledger'):
        collect(folders, tmp_path)
