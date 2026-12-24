import json

import pytest
from fastapi import HTTPException

from backend.bc_status import bc_snapshot


def test_missing_studies_are_pending(tmp_path):
    result = bc_snapshot(tmp_path)
    assert result['audit'] == {'state': 'pending'}
    assert result['human_gold'] is False
    assert result['candidate_promoted'] is False


def test_partial_is_not_finished(tmp_path):
    base = tmp_path / 'research/bc_round'
    folder = base / 'packing/version'
    folder.mkdir(parents=True)
    (base / 'packing-pointer.json').write_text(json.dumps({'folder': 'research/bc_round/packing/version'}))
    (folder / 'results.json').write_text(json.dumps({'questions': 80, 'completed': {'original_only': 3}}))
    result = bc_snapshot(tmp_path)['packing']
    assert result['state'] == 'running'
    assert result['result']['completed']['original_only'] == 3


def test_pointer_cannot_read_outside_results(tmp_path):
    base = tmp_path / 'research/bc_round'
    base.mkdir(parents=True)
    (base / 'audit-pointer.json').write_text(json.dumps({'folder': '../../outside'}))
    with pytest.raises(HTTPException, match='审核版本路径超出范围'):
        bc_snapshot(tmp_path)


@pytest.mark.parametrize('result', [None, {'questions': 120, 'reviewed': 0},
                                   {'questions': 120, 'reviewed': 120}])
def test_invalid_verification_does_not_certify_completion(tmp_path, result):
    base = tmp_path / 'research/bc_round'
    folder = base / 'audit/version'
    folder.mkdir(parents=True)
    (base / 'audit-pointer.json').write_text(json.dumps({'folder': 'research/bc_round/audit/version'}))
    (folder / 'verification.json').write_text(json.dumps({'questions': 120, 'reviewed': 0}))
    if result is not None:
        (folder / 'summary.json').write_text(json.dumps(result))
    state = bc_snapshot(tmp_path)['audit']
    assert state['state'] == 'invalid' and state['integrity_issues']


def test_complete_matching_results_pass(tmp_path):
    base = tmp_path / 'research/bc_round'
    folder = base / 'audit/version'
    folder.mkdir(parents=True)
    (base / 'audit-pointer.json').write_text(json.dumps({'folder': 'research/bc_round/audit/version'}))
    result = {'questions': 120, 'reviewed': 120, 'literal_failure_ids': []}
    for name in ('summary.json', 'verification.json'):
        (folder / name).write_text(json.dumps(result))
    assert bc_snapshot(tmp_path)['audit']['state'] == 'finished'
