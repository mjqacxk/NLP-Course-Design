import json

import httpx
import pytest

from research.local_secondary_client import ENDPOINT, MODEL, SecondaryReaderClient


def test_second_family_uses_its_own_endpoint_and_replays_without_primary_calls(tmp_path):
    calls = []

    def respond(request):
        body = json.loads(request.content)
        calls.append((str(request.url), body))
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': '[FIXTURE] response'}}],
                                       'usage': {'prompt_tokens': 10, 'completion_tokens': 4}})

    client = SecondaryReaderClient(tmp_path, transport=httpx.MockTransport(respond))
    for _ in range(2):
        assert client.chat([{'role': 'user', 'content': '[FIXTURE] question'}]) == '[FIXTURE] response'
    assert len(calls) == 1 and calls[0][0] == ENDPOINT and calls[0][1]['model'] == MODEL
    assert 'chat_template_kwargs' not in calls[0][1]
    assert client.stats()['requests'] == 1 and client.stats()['paid_api_requests'] == 0
    with pytest.raises(ValueError, match='dedicated local model endpoint'):
        client.request('https://api.deepseek.com/chat/completions', {'model': MODEL}, 'llm')
    assert len(calls) == 1


def test_incomplete_secondary_response_stays_charged_and_is_never_silently_retried(tmp_path):
    calls = []

    def respond(request):
        calls.append(str(request.url))
        return httpx.Response(200, json={'choices': [{'finish_reason': 'length', 'message': {'content': '[FIXTURE] cut off'}}],
                                       'usage': {'prompt_tokens': 10, 'completion_tokens': 256}})

    client = SecondaryReaderClient(tmp_path, transport=httpx.MockTransport(respond))
    messages = [{'role': 'user', 'content': '[FIXTURE] question'}]
    with pytest.raises(ValueError, match='incomplete'):
        client.chat(messages)
    with pytest.raises(RuntimeError, match='Failed or unknown secondary component retained'):
        client.chat(messages)
    assert len(calls) == 1 and client.stats()['states'] == {'failed': 1}
    assert client.stats()['input_tokens_charged'] == 8192 and client.stats()['output_tokens_charged'] == 256
