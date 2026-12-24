import json

import httpx
import pytest

from research.large_local_client import LocalStudyClient
from research.large_local_study import answer_one, pair_stats
from research.chronology_study import evaluator
from research.public_benchmark import ROOT


@pytest.mark.parametrize('model,port', [('deepseek-flash', 8777), ('qwen3-4b-q4km', 8778), ('qwen25-3b-q4km', 443)])
def test_large_local_client_accepts_only_frozen_loopback_model_pairs(tmp_path, model, port):
    with pytest.raises(ValueError):
        LocalStudyClient(tmp_path, model, port)


def test_large_client_reloads_only_hash_verified_receipts(tmp_path):
    calls = []
    def respond(request):
        calls.append(request)
        return httpx.Response(200, json={'choices': [{'message': {'content': '{"answer":"[FIXTURE]","citations":[]}'}, 'finish_reason': 'stop'}]})
    client = LocalStudyClient(tmp_path, 'qwen3-4b-q4km', 8777, transport=httpx.MockTransport(respond))
    messages = [{'role': 'user', 'content': '[FIXTURE]'}]
    first = client.invoke(messages)
    assert LocalStudyClient(tmp_path, 'qwen3-4b-q4km', 8777).invoke(messages) == first and len(calls) == 1
    first[1].write_text('{}')
    with pytest.raises(ValueError, match='response changed'):
        client.invoke(messages)
    assert calls[0].url.host == '127.0.0.1'
    assert json.loads(calls[0].content)['chat_template_kwargs'] == {'enable_thinking': False}


def test_reference_labels_do_not_enter_any_large_study_inference_method(tmp_path):
    class Client:
        model = 'fixture'
        folder = tmp_path
        def invoke(self, messages):
            assert 'REFERENCE_SENTINEL' not in json.dumps(messages)
            receipt = tmp_path / 'receipt.json'
            receipt.write_text('{}')
            return '{"answer":"Alice","citations":["S0:0"]}', receipt
    question = {'id': 'q', 'type': 'comparison', 'question': 'Who is Alice?', 'documents': [
        {'id': 'Alice', 'title': 'Alice', 'text': '[FIXTURE] Alice is a writer.', 'sentences': ['[FIXTURE] Alice is a writer.']}]}
    ref = {'reference_answer': 'REFERENCE_SENTINEL', 'supporting_facts': [['Alice', 0]], 'gold_documents': ['Alice']}
    for method in ('original_reader', 'strong_reader', 'exact_priority', 'contextual_pairs'):
        result = answer_one(Client(), question, ref, evaluator(ROOT), method)
        assert result['parsed']['answer'] == 'Alice' and result['packing']['labels_accessed'] is False


def test_cluster_intervals_report_family_adjusted_primary_and_keep_failures():
    questions = [{'id': 'a', 'type': 'bridge'}, {'id': 'b', 'type': 'comparison'}]
    refs = {'a': {'gold_documents': ['A']}, 'b': {'gold_documents': ['B']}}
    rows = [{'question_id': q, 'method': method, 'answer_f1': value} for q, method, value in
            [('a', 'candidate', 1), ('a', 'baseline', 0), ('b', 'candidate', 0), ('b', 'baseline', 1)]]
    result = pair_stats(rows, questions, refs, 'candidate', 'baseline')
    assert result['complete_pairs'] == result['planned_pairs'] == 2
    assert result['mean_difference'] == 0 and result['wins'] == result['losses'] == 1
    assert result['cluster_ci97_5'][0] <= result['cluster_ci95'][0]
    assert result['familywise_primary_alpha'] == .05
