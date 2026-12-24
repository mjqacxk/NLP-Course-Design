import json

import httpx
import pytest

from research.autonomous_dataset import qa_ids, select
from research.local_evidence import METHODS, pack, size
from research.local_qa_study import LocalClient, parse, score_answer
from research.hotpot_qa_core import official_metrics
from research.public_benchmark import ROOT, sha256


def documents():
    return [{'id': 'Alpha', 'title': 'Alpha', 'sentences': ['[FIXTURE] Alpha was born in 1900.', 'Alpha worked with Beta.'],
             'text': '[FIXTURE] Alpha was born in 1900. Alpha worked with Beta.'},
            {'id': 'Beta', 'title': 'Beta', 'sentences': ['[FIXTURE] Beta was born in 1950.'], 'text': '[FIXTURE] Beta was born in 1950.'}]


def test_attribute_packing_retains_original_source_sentences_and_source_balance():
    docs = documents()
    evidence, meta = pack('Who is younger, Alpha or Beta?', docs, 'attribute_evidence', 300)
    assert meta['reference_labels_used'] is False
    assert evidence[0]['document_id'] != evidence[1]['document_id']
    assert {row['sentence_index'] for row in evidence[:2]} == {0}
    assert meta['tokens'] == size(evidence) <= 300
    assert all(row['text'] == docs[int(row['id'][1])]['sentences'][row['sentence_index']] for row in evidence)


@pytest.mark.parametrize('method', METHODS[:-1])
def test_reference_labels_cannot_enter_ordinary_packing(method):
    with pytest.raises(ValueError, match='forbidden'):
        pack('Fixture', documents(), method, supporting_facts=[['Alpha', 0]])


def test_oracle_is_explicit_and_cites_actual_sentence_locators():
    with pytest.raises(ValueError, match='explicit reference'):
        pack('Fixture', documents(), 'oracle_support')
    evidence, meta = pack('Fixture', documents(), 'oracle_support', supporting_facts=[['Beta', 0]])
    assert len(evidence) == 1 and evidence[0]['id'] == 'S1:0' and meta['reference_labels_used'] is True


@pytest.mark.parametrize('url', ['https://api.deepseek.com/v1/chat/completions', 'http://localhost:8777/v1/chat/completions',
                                'http://127.0.0.1:8765/v1/chat/completions', 'http://user@127.0.0.1:8777/v1/chat/completions'])
def test_local_client_rejects_any_other_endpoint(tmp_path, url):
    with pytest.raises(ValueError, match='loopback'):
        LocalClient(tmp_path, url)


def test_local_response_cache_avoids_repeat_inference_after_resume(tmp_path):
    calls = []

    def respond(request):
        calls.append(request)
        return httpx.Response(200, json={'choices': [{'message': {'content': '{"answer":"[FIXTURE]","citations":[]}'}, 'finish_reason': 'stop'}]})

    messages = [{'role': 'user', 'content': '[FIXTURE]'}]
    client = LocalClient(tmp_path, transport=httpx.MockTransport(respond))
    first = client.invoke(messages)
    assert LocalClient(tmp_path).invoke(messages) == first
    assert len(calls) == len(list((tmp_path / 'requests').glob('*.json'))) == 1
    body = json.loads(calls[0].content)
    assert body['chat_template_kwargs']['enable_thinking'] is False and body['temperature'] == 0


def test_unprovided_sentence_citation_and_partial_answer_are_rejected(tmp_path):
    evidence, _ = pack('Fixture', documents(), 'title_bm25')
    with pytest.raises(ValueError, match='unprovided'):
        parse('{"answer":"Alpha","citations":["S0:999"]}', evidence)
    client = LocalClient(tmp_path, transport=httpx.MockTransport(lambda _: httpx.Response(200, json={
        'choices': [{'message': {'content': '{"answer":'}, 'finish_reason': 'length'}]})))
    with pytest.raises(ValueError, match='incomplete'):
        client.invoke([{'role': 'user', 'content': '[FIXTURE]'}])


def test_answer_and_joint_support_metrics_do_not_confuse_source_identity_with_support():
    source = ROOT / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py'
    metric = official_metrics(source, sha256(source))
    evidence, _ = pack('Fixture', documents(), 'title_bm25')
    reference = {'reference_answer': 'Beta', 'supporting_facts': [['Alpha', 0], ['Beta', 0]]}
    partial = score_answer({'answer': 'Beta', 'citations': ['S1:0']}, evidence, reference, metric)
    complete = score_answer({'answer': 'Beta', 'citations': ['S0:0', 'S1:0']}, evidence, reference, metric)
    assert partial['answer_f1'] == complete['answer_f1'] == 1
    assert partial['joint_f1'] < complete['joint_f1'] == 1
    assert partial['claim_entailment_human_reviewed'] is False


def test_sampling_rejects_previous_sources_and_is_independent_of_scores():
    raw = [{'id': 'a', 'question': '[FIXTURE] Alpha?', 'answer': 'Alpha', 'type': 'bridge', 'level': 'easy',
            'context': {'title': ['Alpha', 'Beta'], 'sentences': [['Alpha.'], ['Beta.']]},
            'supporting_facts': {'title': ['Alpha', 'Beta'], 'sent_id': [0, 0]}}]
    with pytest.raises(ValueError, match='Insufficient'):
        select(raw, count=1, blocked_titles={'alpha'}, blocked_questions=set(), blocked_ids=set(), seed='fixture')
    selected, _ = select(raw, count=1, blocked_titles=set(), blocked_questions=set(), blocked_ids=set(), seed='fixture')
    assert selected[0]['reference_origin'] == 'publisher_human_annotation'
    assert qa_ids(selected, {'bridge': 1}, 'fixture') == ['a']


def test_runtime_reinstall_preserves_matching_binary_without_rewriting_loaded_files(tmp_path, monkeypatch):
    import zipfile
    from research import local_runtime
    from research.public_benchmark import write_json
    base = tmp_path / 'data/local_runtime'
    base.mkdir(parents=True)
    weights = base / 'fixture.gguf'
    weights.write_bytes(b'[FIXTURE] weights')
    model = {'filename': weights.name, 'repository': 'fixture', 'revision': 'fixture', 'bytes': weights.stat().st_size, 'sha256': sha256(weights)}
    monkeypatch.setattr(local_runtime, 'MODEL', model)
    archive = base / 'fixture.zip'
    with zipfile.ZipFile(archive, 'w') as bundle:
        bundle.writestr('fixture.dll', b'[FIXTURE] binary')
    spec = {'model': model, 'tag': local_runtime.TAG, 'asset': archive.name, 'url': 'fixture',
            'sha256': sha256(archive), 'bytes': archive.stat().st_size}
    write_json(base / 'runtime_spec.json', spec)
    local_runtime.install(tmp_path)
    binary = base / local_runtime.TAG / 'fixture.dll'
    before = binary.stat().st_mtime_ns
    local_runtime.install(tmp_path)
    assert binary.stat().st_mtime_ns == before and binary.read_bytes() == b'[FIXTURE] binary'
