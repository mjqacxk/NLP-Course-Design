import pytest

from research import course_component as component
from research import course_dispatch as dispatch
from research.public_benchmark import sha256
from research.reproduction_io import write_json


def test_incomplete_validation_keeps_course_dispatch_read_only(tmp_path):
    write_json(tmp_path / 'research/completion/validation_study_pointer.json', {'id': 'fixture', 'folder': 'data/validation'})
    write_json(tmp_path / 'research/completion/validation_study_status.json', {'id': 'fixture', 'complete': False, 'outcomes': 0})
    assert dispatch.plan(tmp_path)['state'] == 'waiting_for_validation'
    assert not (tmp_path / 'data').exists()


def test_ready_validation_waits_for_the_frozen_candidate_before_course_label_creation(tmp_path, monkeypatch):
    monkeypatch.setattr(dispatch, 'require_validation', lambda *args: (None, None))
    assert dispatch.plan(tmp_path)['state'] == 'waiting_for_selected_candidate'
    write_json(tmp_path / 'research/completion/independent_confirmation_protocol.json', {'fixture': True})
    result = dispatch.plan(tmp_path)
    assert result['action'] == {'command': 'prepare_labels', 'limit': 1}
    assert not (tmp_path / 'data').exists()


def test_insufficient_silver_labels_do_not_become_a_dataset_or_stop_other_research(tmp_path, monkeypatch):
    folder = tmp_path / 'data/fixture-labels'
    folder.mkdir(parents=True)

    def insufficient(*args):
        raise ValueError('Insufficient independently prompted Silver approvals; fixed category quota stays unchanged: multi_hop 4/10')

    monkeypatch.setattr(component.course_silver, 'freeze', insufficient)
    monkeypatch.setattr(component.course_silver, 'prepare', lambda *args: (folder, {}, [], {}, []))
    result = component.execute({'command': 'freeze_labels', 'limit': 1}, tmp_path)
    assert result['other_research_work_may_continue'] and not result['dataset_frozen']
    assert not (folder / 'dataset.json').exists()
    completion = tmp_path / 'research/completion'
    write_json(completion / 'independent_confirmation_protocol.json', {'fixture': True})
    write_json(completion / 'course_review_pointer.json', {'id': folder.name, 'folder': folder.relative_to(tmp_path).as_posix()})
    write_json(folder / 'protocol.json', {'spec': {'code_sha256': {}}})
    monkeypatch.setattr(dispatch, 'require_validation', lambda *args: (None, None))
    pending = dispatch.plan(tmp_path)
    assert pending['state'] == 'label_revision_required' and pending['action'] is None and not pending['complete']


def test_other_failures_are_not_suppressed_as_label_shortage(tmp_path, monkeypatch):
    def changed(*args):
        raise ValueError('Frozen original source differs')

    monkeypatch.setattr(component.course_silver, 'freeze', changed)
    with pytest.raises(ValueError, match='Frozen original source'):
        component.execute({'command': 'freeze_labels', 'limit': 1}, tmp_path)


def test_course_dispatch_uses_actual_draft_files_and_separates_procedural_refusals_from_critics(tmp_path, monkeypatch):
    monkeypatch.setattr(dispatch, 'require_validation', lambda *args: (None, None))
    folder, completion = tmp_path / 'data/fixture-labels', tmp_path / 'research/completion'
    write_json(completion / 'independent_confirmation_protocol.json', {'fixture': True})
    write_json(completion / 'course_review_pointer.json', {'id': 'fixture', 'folder': folder.relative_to(tmp_path).as_posix()})
    source = tmp_path / 'fixture-code.py'
    source.write_text('# [FIXTURE] frozen code', encoding='utf-8')
    write_json(folder / 'protocol.json', {'spec': {'code_sha256': {'fixture-code.py': sha256(source)}}})
    write_json(folder / 'tasks.json', [{'id': 'fixture-answerable', 'category': 'definition'},
                                      {'id': 'fixture-refusal', 'category': 'scope_refusal'}])
    assert dispatch.plan(tmp_path)['action']['command'] == 'drafts'
    write_json(folder / 'drafts/fixture-answerable.json', {'validated': {'fixture': True}})
    write_json(folder / 'drafts/fixture-refusal.json', {'validated': {'fixture': True}, 'model_requests': 0})
    assert dispatch.plan(tmp_path)['action']['command'] == 'reviews'
    for critic in ('direct', 'adversarial'):
        write_json(folder / 'reviews' / ('fixture-answerable-' + critic + '.json'), {'fixture': True})
    assert dispatch.plan(tmp_path)['action']['command'] == 'freeze_labels'


def test_unknown_or_unbounded_course_component_is_rejected_before_any_data_access():
    with pytest.raises(ValueError, match='Unknown or unbounded'):
        component.execute({'command': 'fixture-unrecognized', 'limit': 1})
    with pytest.raises(ValueError, match='Unknown or unbounded'):
        component.execute({'command': 'drafts', 'limit': 0})
