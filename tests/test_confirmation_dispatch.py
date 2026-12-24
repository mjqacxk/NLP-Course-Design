import pytest

from research import confirmation_dispatch as dispatch
from research.public_benchmark import sha256
from research.reproduction_io import write_json


def test_dispatch_waits_without_creating_or_opening_an_independent_dataset(tmp_path):
    write_json(tmp_path / 'research/completion/validation_study_pointer.json', {'id': 'fixture', 'folder': 'data/validation'})
    write_json(tmp_path / 'research/completion/validation_study_status.json', {'id': 'fixture', 'complete': False, 'outcomes': 0})
    result = dispatch.plan(tmp_path)
    assert result['state'] == 'waiting_for_complete_validation' and result['action'] is None
    assert not (tmp_path / 'data').exists()


def test_complete_validation_routes_to_candidate_freeze_before_any_new_data(tmp_path, monkeypatch):
    monkeypatch.setattr(dispatch, 'require_validation', lambda *args: (None, None))
    result = dispatch.plan(tmp_path)
    assert result['action']['command'] == 'freeze_candidate' and result['paid_api_requests'] == 0
    assert not tmp_path.exists() or not list(tmp_path.iterdir())


def fixture_studies(tmp_path):
    completion = tmp_path / 'research/completion'
    write_json(completion / 'independent_confirmation_protocol.json', {'fixture': True})
    folders = []
    for source in ('hotpotqa', '2wikimultihopqa'):
        cohort, study = tmp_path / 'data' / (source + '-fixture-cohort'), tmp_path / 'data' / (source + '-fixture-study')
        write_json(cohort / 'dataset.json', {'fixture': True})
        write_json(completion / ('confirmation_' + source + '_pointer.json'), {'folder': cohort.relative_to(tmp_path).as_posix()})
        write_json(completion / ('confirmation_' + source + '_study_pointer.json'), {'folder': study.relative_to(tmp_path).as_posix()})
        write_json(study / 'protocol.json', {'spec': {'methods': ['official'], 'secondary_subset_ids': ['fixture'] if source == 'hotpotqa' else []}})
        write_json(study / 'documents.json', [{'id': 'fixture-doc'}])
        write_json(study / 'questions.json', [{'id': 'fixture'}])
        write_json(study / 'dense_done/fixture.json', {'fixture': True})
        write_json(study / 'graph_done/fixture.json', {'fixture': True})
        write_json(study / 'graph_quality.json', {'fixture': True})
        path = study / 'primary/fixture-official.json'
        write_json(path, {'fixture': True})
        write_json(study / 'primary_analysis.json', {'complete': True, 'raw_result_hashes': {path.name: sha256(path)}})
        folders.append(study)
    return folders


def test_secondary_model_waits_for_other_primary_work_and_uses_a_finite_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(dispatch, 'require_validation', lambda *args: (None, None))
    fixture_studies(tmp_path)
    waiting = dispatch.plan(tmp_path)
    assert waiting['state'] == 'waiting_for_other_primary_model_work' and waiting['action'] is None
    ready = dispatch.plan(tmp_path, allow_secondary=True)
    assert ready['action'] == {'source': 'hotpotqa', 'command': 'secondary', 'limit': 90}


def test_dispatch_rejects_changed_results_instead_of_reusing_a_stale_completion_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(dispatch, 'require_validation', lambda *args: (None, None))
    first, _ = fixture_studies(tmp_path)
    (first / 'primary/fixture-official.json').write_text('{"fixture":"changed"}', encoding='utf-8')
    with pytest.raises(ValueError, match='changed after their offline reconstruction'):
        dispatch.plan(tmp_path, allow_secondary=True)
