import pytest

from backend.reader_confirmation_status import inventory
from research import reader_confirmation
from research.hotpot_model_pilot import write_json
from research.paper_protocol import content_hash
from research.public_benchmark import sha256


def test_confirmation_status_is_readonly_and_empty_without_a_protocol(tmp_path):
    assert inventory(tmp_path)['state'] == 'not_prepared'
    assert not (tmp_path / 'data').exists()


def test_confirmation_rejects_modified_frozen_inputs_before_model_use(tmp_path, monkeypatch):
    code = tmp_path / 'fixture.txt'
    code.write_text('[FIXTURE]')
    spec = {'code_sha256': {'fixture.txt': sha256(code)}, 'previous_sources': {}}
    protocol = {'id': content_hash(spec)[:24], 'spec': spec}
    folder = tmp_path / 'study'
    write_json(folder / 'protocol.json', protocol)
    code.write_text('changed')
    monkeypatch.setattr(reader_confirmation, 'LocalClient', lambda *_: pytest.fail('Model created before validation'))
    with pytest.raises(ValueError, match='input changed'):
        reader_confirmation.execute(tmp_path, folder)


def test_confirmation_inventory_binds_question_results_and_references(tmp_path):
    ident = 'd' * 24
    folder = tmp_path / 'data/reader_confirmations' / ident
    write_json(tmp_path / 'research/reader_confirmation/protocol.json', {'id': ident})
    write_json(folder / 'protocol.json', {'id': ident})
    write_json(folder / 'questions.json', [{'id': 'q', 'question': '[FIXTURE]', 'type': 'bridge'}])
    write_json(folder / 'references.json', {'q': {'reference_answer': '[FIXTURE]'}})
    write_json(folder / 'results/q-instructed_reader.json', {'question_id': 'q', 'method': 'instructed_reader'})
    value = inventory(tmp_path, 'q')
    assert value['planned_tasks'] == 2 and value['selected']['reference']['reference_answer'] == '[FIXTURE]'
    assert value['local_requests'] == 0 and not (folder / 'requests').exists()
    with pytest.raises(ValueError, match='does not belong'):
        inventory(tmp_path, 'untracked')
