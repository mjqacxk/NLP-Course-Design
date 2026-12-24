import json

import pytest

from backend.embedding import ModelUnavailable
from research.hotpot_network_recovery import recover


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def setup(tmp_path, error='ConnectError', response=None):
    write(tmp_path / 'plan.json', {'plan_hash': 'fixture'})
    write(tmp_path / 'tasks/llm-fixture.json', {'id': 'llm-fixture', 'status': 'error', 'message': '[FIXTURE]'})
    for index in range(2):
        write(tmp_path / f'requests/{index}.json', {'operation_id': 'live-llm-fixture', 'error': error, 'response_json': response})


def grant(tmp_path):
    write(tmp_path / 'network_recovery_authorization.json', {'approved': True, 'plan_hash': 'fixture',
                'max_extra_attempts': 12, 'max_rounds_per_component': 1})


def test_network_recovery_needs_explicit_new_rule_and_preserves_receipts(tmp_path):
    setup(tmp_path)
    with pytest.raises(ModelUnavailable, match='not been approved'):
        recover(tmp_path)
    grant(tmp_path)
    result = recover(tmp_path)
    assert result['extra_attempts_reserved'] == 2 and not result['unknown_usage_reservations_released']
    assert not (tmp_path / 'tasks/llm-fixture.json').exists()
    assert (tmp_path / result['original_task_archive']).is_file()
    assert len(list((tmp_path / 'requests').glob('*.json'))) == 2
    write(tmp_path / 'tasks/llm-fixture.json', {'id': 'llm-fixture', 'status': 'error'})
    with pytest.raises(ModelUnavailable, match='already used'):
        recover(tmp_path)


@pytest.mark.parametrize('error,response', [('invalid_response', {}), ('ConnectError', {'choices': []})])
def test_quality_or_returned_response_is_not_automatically_retried(tmp_path, error, response):
    setup(tmp_path, error, response)
    grant(tmp_path)
    with pytest.raises(ModelUnavailable, match='quality/format'):
        recover(tmp_path)


def test_persisted_extra_attempt_allowance_does_not_reset(tmp_path):
    setup(tmp_path)
    grant(tmp_path)
    write(tmp_path / 'network_recovery_history.json', [{'component': str(i), 'extra_attempts_reserved': 2} for i in range(6)])
    with pytest.raises(ModelUnavailable, match='allowance exhausted'):
        recover(tmp_path)


def test_terminal_quality_failure_is_preserved_and_not_included_in_network_recovery(tmp_path):
    setup(tmp_path)
    grant(tmp_path)
    terminal = {'id': 'llm-quality', 'status': 'terminal_failure', 'message': 'fixture invalid extraction'}
    write(tmp_path / 'tasks/llm-quality.json', terminal)
    recover(tmp_path)
    assert json.loads((tmp_path / 'tasks/llm-quality.json').read_text('utf-8')) == terminal
