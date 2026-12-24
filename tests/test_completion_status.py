import json
import sqlite3

import pytest

from backend.completion_status import inventory, read


def test_completion_inventory_reads_real_stamps_without_starting_clients(tmp_path):
    def write(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    ident = 'a' * 24
    write('research/completion/preflight_pointer.json', {'id': ident, 'folder': 'untrusted/ignored'})
    base = 'data/reproduction_local/' + ident
    write(base + '/protocol.json', {'id': ident})
    write(base + '/indexed/doc.json', {'document_id': 'doc'})
    write(base + '/dense_complete.json', {'documents': 200})
    result = inventory(tmp_path)
    assert result['preflight']['graph_documents_indexed'] == 1
    assert result['preflight']['dense']['documents'] == 200
    assert not result['strict_numeric_reproduction_complete']
    assert result['paid_api_requests'] == 0


def test_completion_inventory_rejects_unknown_directory_identity(tmp_path):
    path = tmp_path / 'research/completion/preflight_pointer.json'
    path.parent.mkdir(parents=True)
    path.write_text('{"id":"../../production"}', encoding='utf-8')
    with pytest.raises(ValueError, match='Invalid local preflight identity'):
        inventory(tmp_path)


def test_completion_status_prefers_actual_ledger_to_stale_summary(tmp_path):
    ident = 'b' * 24
    pointer = tmp_path / 'research/completion/preflight_pointer.json'
    pointer.parent.mkdir(parents=True)
    pointer.write_text(json.dumps({'id': ident}), encoding='utf-8')
    folder = tmp_path / 'data/reproduction_local' / ident
    (folder / 'inference').mkdir(parents=True)
    (folder / 'protocol.json').write_text(json.dumps({'id': ident}), encoding='utf-8')
    (folder / 'summary.json').write_text('{"usage":{"requests":1}}', encoding='utf-8')
    with sqlite3.connect(folder / 'inference/ledger.sqlite') as db:
        db.execute('CREATE TABLE requests(state TEXT,input_reserve INTEGER,output_reserve INTEGER)')
        db.executemany('INSERT INTO requests VALUES (?,?,?)', [('success', 10, 2), ('reserved', 8192, 256)])
    usage = inventory(tmp_path)['preflight']['usage']
    assert usage['requests'] == 2 and usage['states'] == {'reserved': 1, 'success': 1}
    assert usage['input_tokens_charged'] == 8202 and usage['read_from_live_ledger']


def test_real_preflight_pass_updates_only_its_milestone(tmp_path):
    folder = tmp_path / 'research/completion'
    folder.mkdir(parents=True)
    (folder / 'roadmap.json').write_text(json.dumps({'milestones': [{'id': 'M2', 'status': 'planned'},
                                                                 {'id': 'M5', 'status': 'planned'}]}), encoding='utf-8')
    (folder / 'local_preflight_validation.json').write_text('{"local_execution_ready":true}', encoding='utf-8')
    result = inventory(tmp_path)
    assert result['milestones'] == [{'id': 'M2', 'status': 'complete'}, {'id': 'M5', 'status': 'planned'}]
    assert not result['strict_numeric_reproduction_complete']


def test_progress_read_retries_windows_replace_lock_without_resetting_state(tmp_path, monkeypatch):
    from pathlib import Path
    path = tmp_path / 'state.json'
    path.write_text('{"state":"running","completed":77}', encoding='utf-8')
    actual = Path.read_text
    calls = []

    def locked_once(self, *args, **kwargs):
        calls.append(self)
        if len(calls) < 3:
            raise PermissionError('Windows atomic replacement is in progress')
        return actual(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', locked_once)
    assert read(path) == {'state': 'running', 'completed': 77}
    assert len(calls) == 3


def test_corrupt_progress_is_not_silently_reported_as_empty(tmp_path):
    path = tmp_path / 'state.json'
    path.write_text('{"state":', encoding='utf-8')
    with pytest.raises(json.JSONDecodeError):
        read(path)


def test_formal_progress_uses_actual_tasks_instead_of_a_stale_success_summary(tmp_path):
    from backend.completion_status import paper_progress
    ident = 'c' * 24
    folder = tmp_path / 'research/completion'
    folder.mkdir(parents=True)
    (folder / 'paper_study_pointer.json').write_text(json.dumps({'id': ident}), encoding='utf-8')
    (folder / 'paper_study_status.json').write_text('{"finished_tasks":17500,"complete":true}', encoding='utf-8')
    study = tmp_path / 'data/reproduction_local/paper_studies' / ident
    study.mkdir(parents=True)
    with sqlite3.connect(study / 'tasks.sqlite') as db:
        db.execute('CREATE TABLE tasks(state TEXT)')
        db.executemany('INSERT INTO tasks VALUES (?)', [('completed',), ('failed',), ('pending',)])
    actual = paper_progress(tmp_path)
    assert actual['planned_tasks'] == 3 and actual['finished_tasks'] == 2 and actual['failed_tasks'] == 1
    assert not actual['complete'] and actual['read_from_live_task_board']


def test_missing_or_reused_controller_pid_cannot_keep_a_running_badge(tmp_path, monkeypatch):
    from backend import completion_status as status
    path = tmp_path / 'research/completion/local_scheduler.json'
    path.parent.mkdir(parents=True)
    path.write_text('{"state":"running","process_id":123,"current_stage":"graph"}', encoding='utf-8')
    before = path.read_bytes()
    monkeypatch.setattr(status, 'controller_liveness', lambda *args: False)
    actual = status.scheduler_progress(tmp_path)
    assert actual['state'] == 'interrupted_process_missing' and actual['recorded_state'] == 'running'
    assert path.read_bytes() == before
    monkeypatch.setattr(status, 'controller_liveness', lambda *args: None)
    assert status.scheduler_progress(tmp_path)['state'] == 'running'
    assert status.scheduler_progress(tmp_path)['controller_live'] is None


def test_controller_liveness_rejects_another_process_even_if_its_pid_exists(tmp_path, monkeypatch):
    from backend import completion_status as status

    class OtherProcess:
        def __init__(self, pid):
            pass

        def is_running(self):
            return True

        def status(self):
            return 'running'

        def name(self):
            return 'notepad.exe'

    monkeypatch.setattr(status.psutil, 'Process', OtherProcess)
    assert status.controller_liveness(123, tmp_path) is False


def test_analysis_preregistration_cannot_be_presented_as_a_frozen_candidate_or_finished_test(tmp_path):
    folder = tmp_path / 'research/completion'
    folder.mkdir(parents=True)
    (folder / 'validation_analysis_protocol.json').write_text('{"id":"fixture-prereg","validation_answers_at_freeze":0}', encoding='utf-8')
    result = inventory(tmp_path)['independent_confirmation']
    assert result['analysis_preregistered'] and result['validation_answers_at_preregistration'] == 0
    assert not result['final_candidate_frozen'] and result['planned_primary_questions'] is None
    assert result['hotpot_dataset'] == result['external_dataset'] == {}


def test_independent_progress_reads_result_files_without_claiming_confirmed_effect(tmp_path):
    from backend.completion_status import confirmation_progress
    ident = 'd' * 24
    folder = tmp_path / 'data/reproduction_local/confirmation_studies' / ident
    completion = tmp_path / 'research/completion'
    completion.mkdir(parents=True)
    folder.mkdir(parents=True)
    (completion / 'confirmation_hotpotqa_study_pointer.json').write_text(json.dumps({'id': ident}), encoding='utf-8')
    (folder / 'protocol.json').write_text(json.dumps({'id': ident, 'spec': {'questions': 500, 'methods': ['official', 'candidate'],
                                                                        'secondary_subset_ids': ['fixture']}}), encoding='utf-8')
    (folder / 'summary.json').write_text('{"primary_outcomes":1000,"independent_effect_confirmed":true}', encoding='utf-8')
    (folder / 'primary').mkdir()
    (folder / 'primary/fixture-official.json').write_text('{"fixture":true}', encoding='utf-8')
    actual = confirmation_progress(tmp_path, 'hotpotqa')
    assert actual['primary_outcomes'] == 1 and actual['primary_planned'] == 1000
    assert actual['secondary_outcomes'] == 0 and actual['secondary_planned'] == 2
    assert actual['read_from_actual_result_files'] and not actual['independent_effect_confirmed']


def test_course_source_inventory_and_stale_status_do_not_count_as_frozen_questions(tmp_path):
    def write(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding='utf-8')

    source_id = 'e' * 24
    source = 'data/reproduction_local/course_sources/' + source_id
    write('research/completion/course_source_pointer.json', {'id': source_id})
    write(source + '/sources.json', [{}, {}])
    write(source + '/textual_corpus_sources.json', [{}])
    write(source + '/withheld_sources.json', [{}])
    write('research/completion/course_silver_dataset.json', {'answerable_silver': 50, 'separate_scope_refusals': 20})
    write('research/completion/course_grading_status.json', {'outcomes': 1260, 'complete': True})
    result = inventory(tmp_path)['course_transfer']
    assert (result['candidate_pages'], result['textual_pages'], result['reserved_refusal_pages']) == (2, 1, 1)
    assert result['answerable_silver_frozen'] == result['refusals_frozen'] == result['grades_recorded'] == 0
    assert not result['analysis_recorded'] and not result['human_gold']

    label_id = 'f' * 24
    label = 'data/reproduction_local/course_reviews/' + label_id
    write('research/completion/course_review_pointer.json', {'id': label_id})
    write(label + '/protocol.json', {'id': label_id})
    write(label + '/drafts/course-refusal-001.json', {'source_scope_proof_sha256': 'fixture'})
    result = inventory(tmp_path)['course_transfer']
    assert result['drafts_recorded'] == 1 and result['refusals_frozen'] == 0
    write(label + '/dataset.json', {'answerable_silver': 50, 'separate_scope_refusals': 20})
    result = inventory(tmp_path)['course_transfer']
    assert result['answerable_silver_frozen'] == 50 and result['refusals_frozen'] == 20
