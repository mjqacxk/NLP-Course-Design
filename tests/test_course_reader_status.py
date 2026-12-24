import json

import pytest

from backend.course_reader_status import reader_snapshot
from backend.parsing import digest


def study(tmp_path, complete=True):
    folder = tmp_path / 'data/acceptance/course-reader-upgrade/development-published'
    folder.mkdir(parents=True)
    value = {'complete': complete, 'questions': 2, 'completed': 2 if complete else 1,
             'rows': [{'id': 'a', 'kind': 'development', 'question': 'Question A'},
                      {'id': 'b', 'kind': 'development', 'question': 'Question B'}]}
    path = folder / 'results.json'
    path.write_text(json.dumps(value), encoding='utf-8')
    (folder / 'verification.json').write_text(json.dumps({
        'complete': complete, 'results_sha256': digest(path)}), encoding='utf-8')
    return folder, path


def test_snapshot_selects_one_case_and_distinguishes_incomplete_runs(tmp_path):
    study(tmp_path, complete=False)
    value = reader_snapshot(tmp_path, question='b')
    assert value['studies']['development']['state'] == 'running'
    assert value['studies']['extension']['state'] == 'unavailable'
    assert value['selected']['case']['id'] == 'b'
    assert len(value['selected']['cases']) == 2
    assert 'rows' not in value['studies']['development']


def test_snapshot_detects_modified_results_and_mismatched_semantic_review(tmp_path):
    folder, path = study(tmp_path)
    assert reader_snapshot(tmp_path)['studies']['development']['verified']
    (folder / 'semantic-review.json').write_text(json.dumps({
        'results_sha256': 'wrong-version', 'summary': 'review'}), encoding='utf-8')
    with pytest.raises(ValueError, match='逐题复查'):
        reader_snapshot(tmp_path)
    path.write_text(path.read_text('utf-8') + '\n', encoding='utf-8')
    with pytest.raises(ValueError, match='指纹不一致'):
        reader_snapshot(tmp_path)
