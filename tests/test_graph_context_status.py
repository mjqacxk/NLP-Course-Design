import pytest

from backend.graph_context_status import inventory
from research.hotpot_model_pilot import write_json


def test_missing_study_inventory_never_creates_data_or_calls_models(tmp_path):
    assert inventory(tmp_path)['state'] == 'not_prepared'
    assert not (tmp_path / 'data').exists()


def fixture(tmp_path):
    ident, parent = 'e' * 24, 'f' * 24
    folder = tmp_path / 'data/graph_context_studies' / ident
    old = tmp_path / 'data/hotpot_model_pilots' / parent
    plan = {'id': ident, 'spec': {'config': {'parent_pilot': parent, 'caps': {'usd': .25}}}, 'planned_method_tasks': 1}
    write_json(tmp_path / 'research/graph_context/plan.json', plan)
    write_json(folder / 'plan.json', plan)
    write_json(old / 'questions.json', [{'id': 'q', 'question': '[FIXTURE]', 'type': 'bridge', 'documents': []}])
    write_json(old / 'references.json', {'q': {'answer': '[FIXTURE]', 'gold_documents': []}})
    write_json(folder / 'tasks_manifest.json', [{'question_id': 'q', 'method': 'balanced', 'evidence': {'relationships': 1},
                                               'prompt': '{"graph":[],"passages":[]}'}])
    for method in ('bge', 'hyde', 'lightrag_full'):
        write_json(old / 'results' / ('q-' + method + '.json'), {'question_id': 'q', 'method': method})
    return folder


def test_inventory_exposes_answers_context_sources_and_real_progress_without_new_ledgers(tmp_path):
    folder = fixture(tmp_path)
    write_json(folder / 'results/q-balanced.json', {'question_id': 'q', 'method': 'balanced'})
    result = inventory(tmp_path, 'q')
    assert result['state'] == 'complete' and result['completed_tasks'] == 1
    assert len(result['results']) == 4 and result['contexts'][0]['evidence']['relationships'] == 1
    assert result['selected']['reference']['answer'] == '[FIXTURE]'
    assert result['llm_usage']['requests'] == 0 and result['independent_test'] is False
    assert not (folder / 'model_state').exists()
    with pytest.raises(ValueError, match='not belong'):
        inventory(tmp_path, '../untracked')


def test_inventory_requires_frozen_and_published_plans_to_agree(tmp_path):
    folder = fixture(tmp_path)
    write_json(folder / 'plan.json', {'id': 'changed'})
    with pytest.raises(ValueError, match='plans differ'):
        inventory(tmp_path)
