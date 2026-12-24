import pytest

from backend.large_study_status import inventory
from research.hotpot_model_pilot import write_json


def test_large_study_empty_state_never_creates_provider_or_data(tmp_path):
    assert inventory(tmp_path)['state'] == 'not_prepared'
    assert not (tmp_path / 'data').exists()


def test_large_study_status_reads_question_provenance_and_actual_saved_progress(tmp_path):
    ident = 'e' * 24
    folder = tmp_path / 'data/large_local_studies' / ident
    protocol = {'id': ident, 'spec': {'config': {'interpretation': '[FIXTURE]'}}}
    write_json(tmp_path / 'research/large_study/protocol.json', protocol)
    write_json(folder / 'protocol.json', protocol)
    write_json(folder / 'questions.json', [{'id': 'q', 'question': '[FIXTURE]', 'type': 'bridge'}])
    write_json(folder / 'references.json', {'q': {'reference_answer': '[FIXTURE]'}})
    write_json(folder / 'primary/results/q-strong_reader.json', {'question_id': 'q', 'method': 'strong_reader'})
    result = inventory(tmp_path, 'q')
    assert result['progress']['primary'] == 1 and result['selected']['reference']['reference_answer'] == '[FIXTURE]'
    assert result['local_requests'] == 0 and not (folder / 'inference').exists()
    with pytest.raises(ValueError, match='does not belong'):
        inventory(tmp_path, 'untracked')
