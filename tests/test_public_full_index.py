import json

import pytest

from research import public_full_index


def test_full_index_cannot_start_when_trained_baseline_has_format_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(public_full_index, 'ROOT', tmp_path)
    folder = tmp_path / 'research/completion'
    folder.mkdir(parents=True)
    values = {'preflight_audit.json': {'complete': True, 'valid_format_and_citation_identity': 25},
              'query_profile_status.json': {'with_original_chunks': 25}, 'representative_status.json': {'complete': True},
              'graphrag_local_status.json': {'state': 'complete'},
              'rq_local_status.json': {'state': 'complete', 'format_preflight_passed': False}}
    for name, value in values.items():
        (folder / name).write_text(json.dumps(value), encoding='utf-8')
    with pytest.raises(ValueError, match='format preflight must pass'):
        public_full_index.freeze_plan()
    assert not (folder / 'full_execution_plan.json').exists()
