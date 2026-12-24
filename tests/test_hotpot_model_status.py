import json

import pytest

from backend.hotpot_model_status import inventory


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def test_no_model_pilot_status_creates_no_provider_or_data(tmp_path):
    assert inventory(tmp_path)['state'] == 'not_prepared'
    assert not (tmp_path / 'data').exists()


def test_model_status_reads_sources_scores_and_caps_without_creating_ledgers(tmp_path):
    ident = 'e' * 24
    folder = tmp_path / 'data/hotpot_model_pilots' / ident
    plan = {'id': ident, 'plan_hash': 'fixture', 'planned_answers': 1, 'questions': 1, 'config': {'caps': {'usd': 1}}}
    write(folder / 'plan.json', plan)
    write(tmp_path / 'research/hotpot_model_pilot/plan.json', plan)
    write(folder / 'questions.json', [{'id': 'q', 'question': '[FIXTURE]', 'type': 'bridge', 'documents': []}])
    write(folder / 'references.json', {'q': {'answer': '[FIXTURE]', 'gold_documents': []}})
    write(folder / 'results/q-method.json', {'question_id': 'q', 'method': 'fixture', 'parsed': {'answer': '[FIXTURE]'}})
    value = inventory(tmp_path, 'q')
    assert value['state'] == 'complete' and value['completed_answers'] == 1 and value['course_gold'] is False
    assert value['llm_usage']['requests'] == 0 and value['selected']['reference']['answer'] == '[FIXTURE]'
    assert not (folder / 'model_state').exists()
    with pytest.raises(ValueError, match='not belong'):
        inventory(tmp_path, 'untracked')
