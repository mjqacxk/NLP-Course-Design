import httpx
import pytest

from research.local_reproduction_client import ANSWER_SCHEMA, LocalReproductionClient


def test_schema_local_receipt_resume_does_not_repeat_or_accept_remote_endpoint(tmp_path):
    calls = []

    def post(request):
        calls.append(request)
        assert request.url.host == '127.0.0.1' and not request.headers.get('authorization')
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': '{"answer":"yes","citations":[]}'}}],
                                         'usage': {'prompt_tokens': 24, 'completion_tokens': 8}})

    client = LocalReproductionClient(tmp_path, transport=httpx.MockTransport(post))
    messages = [{'role': 'user', 'content': 'Does supplied evidence establish this?'}]
    assert client.chat(messages, schema=ANSWER_SCHEMA) == client.chat(messages, schema=ANSWER_SCHEMA)
    assert len(calls) == 1 and client.stats()['requests'] == 1
    assert client.stats()['input_tokens_charged'] == 24
    with pytest.raises(ValueError, match='Dedicated local endpoints'):
        client.request('https://api.deepseek.com/chat/completions', {}, 'llm')
    receipt = next((tmp_path / 'requests').glob('*.json'))
    receipt.write_text('{}')
    with pytest.raises(ValueError, match='receipt hash'):
        client.chat(messages, schema=ANSWER_SCHEMA)


def test_unknown_and_failed_requests_keep_reservations_and_are_not_repeated(tmp_path):
    calls = []

    def fail(request):
        calls.append(request)
        raise httpx.ConnectError('Offline failure', request=request)

    client = LocalReproductionClient(tmp_path, caps={'requests': 1, 'input_tokens': 8192, 'output_tokens': 1800},
                                     transport=httpx.MockTransport(fail))
    with pytest.raises(httpx.ConnectError):
        client.chat([{'role': 'user', 'content': 'first'}])
    with pytest.raises(RuntimeError, match='unknown local component'):
        client.chat([{'role': 'user', 'content': 'first'}])
    with pytest.raises(RuntimeError, match='cap reached'):
        client.chat([{'role': 'user', 'content': 'different'}])
    assert len(calls) == 1 and client.stats()['input_tokens_charged'] == 8192


def test_embedding_dimensions_batch_order_and_normalization(tmp_path):
    calls = []

    def embed(request):
        import json
        body = json.loads(request.content)
        calls.append(body)
        return httpx.Response(200, json={'data': [{'index': i, 'embedding': [float(i + 1)] + [0.] * 1023}
                                                 for i in reversed(range(len(body['input'])))],
                                         'usage': {'prompt_tokens': 12}})

    client = LocalReproductionClient(tmp_path, transport=httpx.MockTransport(embed))
    vectors = client.embed_sync(['a', 'b', 'c', 'd', 'e'])
    assert vectors.shape == (5, 1024) and (vectors[:, 0] == 1).all()
    assert [len(row['input']) for row in calls] == [4, 1]
