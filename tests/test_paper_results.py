import json
import sqlite3

import pytest

from research.paper_protocol import content_hash
from research.paper_results import JUDGE_SCHEMA, method_win, paired_cell
from research.public_benchmark import sha256


def test_recompute_requires_a_hash_verified_persistent_judge_receipt(tmp_path):
    from research.paper_results import verify_judge_receipt
    endpoint = 'http://127.0.0.1:8777/v1/chat/completions'
    request = {'model': '[FIXTURE]', 'messages': []}
    key = content_hash([endpoint, request])
    path = tmp_path / 'inference/requests' / (key + '.json')
    path.parent.mkdir(parents=True)
    value = {'id': key, 'endpoint': endpoint, 'request_json': request,
             'response_json': {'choices': [{'message': {'content': '[FIXTURE] actual saved response'}}]}}
    path.write_text(json.dumps(value), encoding='utf-8')
    with sqlite3.connect(tmp_path / 'inference/ledger.sqlite') as db:
        db.execute('CREATE TABLE requests(id TEXT,state TEXT,receipt_sha256 TEXT)')
        db.execute('INSERT INTO requests VALUES (?,?,?)', (key, 'success', sha256(path)))
    assert verify_judge_receipt(tmp_path, request, '[FIXTURE] actual saved response') == sha256(path)
    value['response_json']['choices'][0]['message']['content'] = '[FIXTURE] altered response'
    path.write_text(json.dumps(value), encoding='utf-8')
    with pytest.raises(ValueError, match='verified successful persistent request'):
        verify_judge_receipt(tmp_path, request, '[FIXTURE] altered response')


def test_swapping_answer_order_preserves_preference_direction_and_detects_bias():
    assert method_win('Answer 1', 'AB') == method_win('Answer 2', 'BA') == 1
    assert method_win('Tie', 'AB') == .5
    def row(order, winner):
        return {'question_id': 'mix-u1-t1-q1', 'order': order, 'state': 'completed',
                'judgment': {key: {'winner': winner} for key in JUDGE_SCHEMA['properties']}}
    consistent = paired_cell([row('AB', 'Answer 1'), row('BA', 'Answer 2')], planned=1)
    assert consistent['criteria']['Overall']['observed_preference_rate'] == 1
    biased = paired_cell([row('AB', 'Answer 1'), row('BA', 'Answer 1')], planned=1)
    assert biased['order_conflicts'] == 1 and biased['criteria']['Overall']['observed_preference_rate'] == .5


def test_missing_judgments_keep_full_planned_denominator_without_fabricated_scores():
    value = paired_cell([], planned=125)['criteria']['Overall']
    assert value['observed_preference_rate'] is None
    assert value['planned_denominator_bounds'] == [0., 1.]
    assert value['user_cluster_ci95'] is None
