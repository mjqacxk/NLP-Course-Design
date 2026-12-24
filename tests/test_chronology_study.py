import json

import pytest

from backend.chronology_status import inventory
from research.chronology_study import answer, derived, evaluator, run
from research.hotpot_model_pilot import write_json
from research.public_benchmark import ROOT


def question():
    return {'id': 'q', 'type': 'comparison', 'question': 'Who was born first, Alice or Bob?', 'documents': [
        {'id': 'Alice', 'title': 'Alice', 'sentences': ['Alice (born 1980) is a musician.'], 'text': 'Alice (born 1980) is a musician.'},
        {'id': 'Bob', 'title': 'Bob', 'sentences': ['Bob (born 1960) is a musician.'], 'text': 'Bob (born 1960) is a musician.'}]}


def test_reference_answer_never_enters_reader_prompt_or_proof_inputs():
    class Client:
        def invoke(self, messages, **kwargs):
            assert 'REFERENCE_SENTINEL' not in json.dumps(messages)
            return '{"answer":"Alice","citations":["S0:0","S1:0"]}', 'fixture.json'
    q = question()
    reference = {'reference_answer': 'REFERENCE_SENTINEL', 'supporting_facts': [['Alice', 0], ['Bob', 0]]}
    baseline = answer(Client(), q, reference, evaluator(ROOT), 'instructed_reader')
    result = derived(baseline, q, reference, evaluator(ROOT), 'typed', 'grounded_dates')
    assert result['parsed']['answer'] == 'Bob' and result['model_parsed']['answer'] == 'Alice'
    assert result['raw_answer'] == baseline['raw_answer']
    assert result['additional_model_requests'] == 0
    assert result['answer_origin'] == 'deterministic_source_comparison'


def test_unsupported_comparison_retains_exact_model_answer_and_citations():
    q = question()
    q['question'] = 'Are Alice and Bob of the same nationality?'
    base = {'parsed': {'answer': 'insufficient evidence', 'citations': []}, 'evidence': [], 'raw_answer': '[FIXTURE]'}
    result = derived(base, q, {'reference_answer': 'no', 'supporting_facts': [['Alice', 0], ['Bob', 0]]}, evaluator(ROOT), 'typed', 'grounded_dates')
    assert result['parsed'] == base['parsed'] and result['comparison']['applied'] is False


def test_missing_protocol_stops_before_any_local_client_is_created(tmp_path, monkeypatch):
    from research import chronology_study
    monkeypatch.setattr(chronology_study, 'LocalClient', lambda *_: pytest.fail('Client created before validation'))
    with pytest.raises(FileNotFoundError):
        run(tmp_path, tmp_path)


def test_readonly_inventory_exposes_proof_and_denominator_without_inference(tmp_path):
    ident = 'c' * 24
    folder = tmp_path / 'data/chronology_studies' / ident
    protocol = {'id': ident}
    write_json(tmp_path / 'research/chronology/protocol.json', protocol)
    write_json(folder / 'protocol.json', protocol)
    write_json(folder / 'questions.json', [question()])
    write_json(folder / 'references.json', {'q': {'reference_answer': 'Bob'}})
    write_json(folder / 'results/q-grounded_dates.json', {'question_id': 'q', 'comparison': {'applied': True}})
    result = inventory(tmp_path, 'q')
    assert result['planned_tasks'] == 4 and result['results'][0]['comparison']['applied'] is True
    assert result['local_requests'] == result['paid_api_requests'] == 0
    assert not (folder / 'requests').exists()
    with pytest.raises(ValueError, match='does not belong'):
        inventory(tmp_path, 'untracked')
