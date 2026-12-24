import pytest

from backend.autonomous_status import inventory
from research.hotpot_model_pilot import write_json


def test_empty_autonomous_status_has_no_inference_side_effects(tmp_path):
    assert inventory(tmp_path)['state'] == 'not_prepared'
    assert not (tmp_path / 'data').exists()


def test_autonomous_status_distinguishes_public_references_and_course_silver(tmp_path):
    ident = 'a' * 24
    folder = tmp_path / 'data/local_research' / ident
    protocol = {'id': ident, 'spec': {'config': {'review_policy': {'course_reference': 'autonomous_silver_not_human_gold'}}, 'runtime': {'model': {'filename': '[FIXTURE]'}}}}
    write_json(tmp_path / 'research/local_study/protocol.json', protocol)
    write_json(folder / 'protocol.json', protocol)
    write_json(folder / 'course_review/q.json', {'id': 'q', 'question': '[FIXTURE]', 'review_status': 'autonomous_approved', 'issues': [], 'reviewer_kind': 'autonomous'})
    result = inventory(tmp_path, 'q')
    assert result['course']['autonomous_approved'] == 1 and result['selected']['reviewer_kind'] == 'autonomous'
    assert result['paid_api_requests'] == 0 and not (folder / 'requests').exists()
    with pytest.raises(ValueError, match='does not belong'):
        inventory(tmp_path, '../missing')


def test_modified_published_protocol_is_not_presented_as_current(tmp_path):
    ident = 'a' * 24
    write_json(tmp_path / 'research/local_study/protocol.json', {'id': ident})
    write_json(tmp_path / 'data/local_research' / ident / 'protocol.json', {'id': ident, 'modified': True})
    with pytest.raises(ValueError, match='protocols differ'):
        inventory(tmp_path)
