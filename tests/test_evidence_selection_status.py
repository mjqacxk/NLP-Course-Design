import json

import pytest

from backend.evidence_selection_status import inventory


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def test_unprepared_inventory_creates_no_models_or_data(tmp_path):
    assert inventory(tmp_path)['state'] == 'not_prepared'
    assert not (tmp_path / 'data').exists()


def test_saved_external_win_and_loss_cases_keep_public_labels_separate(tmp_path):
    ident = 'd' * 24
    write(tmp_path / 'research/evidence_selection/status.json', {'state': 'complete', 'protocol_id': ident})
    folder = tmp_path / 'data/evidence_selection' / ident / 'external_validation'
    folder.mkdir(parents=True)
    rows = [{'id': 'q', 'question': 'Fixture question', 'type': 'bridge',
             'metrics': {'facet_bridge': {'joint_supporting_paragraph_hit_at_2': 1}, 'exact_title': {'joint_supporting_paragraph_hit_at_2': 0}}}]
    (folder / 'raw.jsonl').write_text(json.dumps(rows[0]) + '\n', encoding='utf-8')
    write(folder / 'inputs.json', [{'id': 'q', 'documents': [{'id': 'a', 'title': 'Fixture', 'text': '[FIXTURE]'}]}])
    value = inventory(tmp_path, 'q')
    assert value['model_requests'] == 0 and value['course_gold_modified'] is False
    assert value['cases'][0]['delta'] == 1 and value['selected']['documents'][0]['title'] == 'Fixture'
    with pytest.raises(ValueError, match='not in'):
        inventory(tmp_path, 'unknown')
