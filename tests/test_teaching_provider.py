import json

import httpx
import pytest

from backend.atomic_io import write_json
from backend.config import Settings
from backend.embedding import ModelUnavailable
from backend.teaching_provider import CloudReaderSession


def test_course_cloud_scope_cache_and_independent_spending_cap(tmp_path, monkeypatch):
    (tmp_path / '.env').write_text('LLM_API_KEY=test-key\n', 'utf-8')
    monkeypatch.setenv('LLM_BASE_URL', 'https://api.deepseek.com')
    monkeypatch.setenv('LLM_MODEL', 'deepseek-flash')
    settings = Settings(root=tmp_path)
    grant = {'approved': True, 'index_id': 'course', 'budget_id': 'reader-test',
             'llm_spec': {**settings.llm_spec, 'max_output_tokens': 1600},
             'scope': {'documents': [{'id': 'doc', 'sha256': 'fixed'}]},
             'llm_caps': {'requests': 1, 'input_tokens': 50000, 'output_tokens': 5000,
                          'cost': .5, 'currency': 'USD', 'input_price': .3, 'output_price': 1.2,
                          'cache_hit_price': .006}}
    write_json(tmp_path / 'data/course_reader_authorization.json', grant)
    messages = [{'role': 'system', 'content': 'Return JSON.'}, {'role': 'user', 'content': 'Question A'}]
    calls = []

    def respond(request):
        calls.append(request)
        body = json.loads(request.content)
        assert body['thinking'] == {'type': 'disabled'}
        return httpx.Response(200, json={'model': 'deepseek-flash',
            'choices': [{'finish_reason': 'stop', 'message': {'content': '{"sections":[],"supplement":"","limitation":""}'}}],
            'usage': {'prompt_tokens': 50, 'completion_tokens': 10}})

    with pytest.raises(ValueError, match='授权'):
        CloudReaderSession(tmp_path, 'other-course', tmp_path / 'inference')
    session = CloudReaderSession(tmp_path, 'course', tmp_path / 'inference', transport=httpx.MockTransport(respond))
    session.validate_scope([{'document_id': 'doc', 'document_sha256': 'fixed'}])
    with pytest.raises(ValueError, match='不在已授权范围'):
        session.validate_scope([{'document_id': 'doc', 'document_sha256': 'changed'}])
    raw = session.chat(messages)
    assert session.last_call['requests'] == 1
    assert session.chat(messages) == raw and session.last_call['requests'] == 0
    with pytest.raises(ModelUnavailable, match='预算不足'):
        session.chat([messages[0], {'role': 'user', 'content': 'Question B'}])
    assert len(calls) == session.stats()['requests'] == 1
    assert not (tmp_path / 'data/llm_usage.sqlite').exists()
