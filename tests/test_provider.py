import json

import httpx
import pytest

from backend.config import ROOT, Settings
from backend.models import ModelUnavailable, Provider, operation_id


def configured(tmp_path):
    s = Settings(root=ROOT, data_dir=tmp_path)
    s.enabled, s.max_calls = True, 2
    s.llm_url = s.embed_url = "https://fixture.invalid/v1"
    s.llm_model, s.embed_model, s.embed_dim = "test-llm", "test-embedding", 2
    s.embed_enabled = True
    s.embed_key = "fixture-key"
    s.llm_key = "fixture-llm-key"
    s.llm_provider = "OpenAI-compatible"
    s.llm_input_price = s.llm_output_price = s.llm_cache_price = None
    s.embed_interval = 0
    return s


async def test_http_stream_accounting_and_budget(tmp_path, monkeypatch):
    def handler(request):
        body = json.loads(request.content)
        assert body["temperature"] == 0 and body["stream"]
        text = 'data: {"choices":[{"delta":{"content":"课件证据"}}]}\n\n'
        text += 'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":4}}\n\n'
        text += 'data: [DONE]\n\n'
        return httpx.Response(200, text=text, headers={"content-type": "text/event-stream"})
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs))
    s = configured(tmp_path)
    s.max_calls = 1
    p = Provider(s)
    operation_id.set("stream-unit")
    tokens = await p.llm("question", stream=True)
    assert "".join([token async for token in tokens]) == "课件证据"
    usage = p.usage("stream-unit")
    assert usage["api_calls"] == 1 and usage["input_tokens"] == 10 and usage["output_tokens"] == 4
    assert usage["estimated_cost"] is None
    with pytest.raises(ModelUnavailable):
        await p.llm("budget exceeded")


async def test_embedding_dimension_mismatch_is_rejected(tmp_path, monkeypatch):
    def handler(request):
        return httpx.Response(200, json={"data": [{"index": 0, "embedding": [1, 2, 3]}]})
    original = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: original(transport=httpx.MockTransport(handler), **kwargs))
    p = Provider(configured(tmp_path))
    with pytest.raises(ValueError, match="维度"):
        await p.embed(["fixture"])
    assert p.events[0]["error"] == "ValueError"
