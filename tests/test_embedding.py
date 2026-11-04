import asyncio
import json

import httpx
import numpy as np
import pytest
from dotenv import set_key

from backend.config import ROOT, Settings
from backend.embedding import EmbeddingClient, EmbeddingError, ModelUnavailable


def config(tmp_path, *, mock=False):
    s = Settings(root=ROOT, data_dir=tmp_path / "data")
    s.embed_enabled, s.embed_key = True, "fixture-key-never-a-real-key"
    s.embed_mode = "mock" if mock else "real"
    s.embed_model, s.embed_dim = "BAAI/bge-m3", 1024
    s.embed_url = "https://api.siliconflow.cn/v1"
    s.embed_interval, s.embed_max_calls = 0, 20
    s.embed_budget_id = "unit-test-budget"
    return s


def payload(size, reverse=False):
    rows = [{"index": i, "embedding": [float(i + 1)] + [0.0] * 1023} for i in range(size)]
    return {
        "model": "BAAI/bge-m3",
        "data": rows[::-1] if reverse else rows,
        "usage": {"prompt_tokens": 9, "total_tokens": 9},
    }


def test_configuration_alias_and_independent_llm(tmp_path, monkeypatch):
    monkeypatch.delenv("EMBEDDING_CALLS_ENABLED")
    path = tmp_path / ".env"
    path.write_text(
        "EMBEDDING_BINDING_HOST=https://api.siliconflow.cn/v1\nEMBEDDING_BINDING_API_KEY=fixture\nEMBEDDING_MODEL=BAAI/bge-m3\nEMBEDDING_DIM=1024\nEMBEDDING_CALLS_ENABLED=true\nMODEL_CALLS_ENABLED=false\n",
        "utf-8",
    )
    s = Settings(root=tmp_path)
    assert s.embedding_ready and not s.ready
    assert s.embed_key == "fixture"
    assert "fixture" not in json.dumps(s.embedding_spec)
    set_key(path, "EMBEDDING_API_KEY", "conflict")
    with pytest.raises(ValueError, match="冲突"):
        Settings(root=tmp_path)


async def test_batch_order_float_format_and_separate_llm(tmp_path):
    s = config(tmp_path)
    s.enabled, s.llm_key, s.llm_model = False, "", ""

    def handler(request):
        body = json.loads(request.content)
        assert body["encoding_format"] == "float"
        assert "dimensions" not in body
        assert body["model"] == "BAAI/bge-m3"
        assert request.headers["authorization"] == "Bearer " + s.embed_key
        return httpx.Response(200, json=payload(len(body["input"]), reverse=True))

    client = EmbeddingClient(s, transport=httpx.MockTransport(handler), token_counter=len)
    result = await client.embed(["a", "b", "c"])
    assert result.shape == (3, 1024)
    assert list(result[:, 0]) == [1, 2, 3]
    assert client.events[0]["input_tokens"] == 9
    assert s.embed_key not in json.dumps(client.events)


@pytest.mark.parametrize("text", [[], "", "  ", ["valid", ""], ["valid", None]])
async def test_empty_inputs_never_reach_transport(tmp_path, text):
    s = config(tmp_path)
    client = EmbeddingClient(
        s, transport=httpx.MockTransport(lambda _: pytest.fail("no HTTP allowed")), token_counter=len
    )
    with pytest.raises(ValueError):
        await client.embed(text)
    assert client.budget()["used"] == 0


async def test_oversize_input_rejected_without_request(tmp_path):
    s = config(tmp_path)
    client = EmbeddingClient(s, token_counter=len)
    with pytest.raises(ValueError, match="8192"):
        await client.embed("x" * 8193)
    assert not client.events and client.budget()["used"] == 0


@pytest.mark.parametrize(
    "bad",
    ["dimension", "nan", "infinity", "zero", "bool", "model", "missing_data", "duplicate_index", "base64"],
)
def test_response_validation(tmp_path, bad):
    client = EmbeddingClient(config(tmp_path), token_counter=len)
    result = payload(1)
    if bad == "dimension":
        result["data"][0]["embedding"] = [1.0] * 1023
    if bad == "nan":
        result["data"][0]["embedding"][0] = float("nan")
    if bad == "infinity":
        result["data"][0]["embedding"][0] = float("inf")
    if bad == "zero":
        result["data"][0]["embedding"] = [0.0] * 1024
    if bad == "bool":
        result["data"][0]["embedding"][0] = True
    if bad == "model":
        result["model"] = "Pro/BAAI/bge-m3"
    if bad == "missing_data":
        del result["data"]
    if bad == "duplicate_index":
        result["data"] *= 2
    if bad == "base64":
        result["data"][0]["embedding"] = "AAAB"
    with pytest.raises((EmbeddingError, ValueError)):
        client.validate_response(result, 1)


@pytest.mark.parametrize("status,attempts", [(400, 1), (401, 1), (403, 1), (404, 1), (429, 3), (503, 3)])
async def test_http_errors_bounded_and_sanitized(tmp_path, monkeypatch, status, attempts):
    s = config(tmp_path)
    pauses = []

    async def no_wait(delay):
        pauses.append(delay)

    monkeypatch.setattr("backend.embedding.asyncio.sleep", no_wait)

    def handler(request):
        return httpx.Response(status, json={"error": {"message": "Authorization: Bearer " + s.embed_key}})

    client = EmbeddingClient(s, transport=httpx.MockTransport(handler), token_counter=len)
    with pytest.raises(EmbeddingError) as caught:
        await client.embed("hello")
    assert str(status) in str(caught.value) and s.embed_key not in str(caught.value)
    assert len(client.events) == attempts
    assert client.budget()["used"] == attempts
    assert s.embed_key not in json.dumps(client.events)
    assert all(delay <= 8 for delay in pauses)


async def test_timeout_and_cancel(tmp_path, monkeypatch):
    s = config(tmp_path)

    async def no_wait(delay):
        pass

    monkeypatch.setattr("backend.embedding.asyncio.sleep", no_wait)

    def timeout(request):
        raise httpx.ReadTimeout("must not leak " + s.embed_key)

    client = EmbeddingClient(s, transport=httpx.MockTransport(timeout), token_counter=len)
    with pytest.raises(EmbeddingError, match="网络"):
        await client.embed("hello")
    assert len(client.events) == 3
    entered = asyncio.Event()

    async def waiting(request):
        entered.set()
        await asyncio.Event().wait()

    cancellable = EmbeddingClient(s, transport=httpx.MockTransport(waiting), token_counter=len)
    task = asyncio.create_task(cancellable.embed("cancel me"))
    await entered.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cancellable.events[-1]["error"] == "cancelled"


async def test_persistent_budget_survives_new_client(tmp_path):
    s = config(tmp_path)
    s.embed_max_calls = 2
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json=payload(1)))
    await EmbeddingClient(s, transport=transport, token_counter=len).embed("first")
    client = EmbeddingClient(s, transport=transport, token_counter=len)
    await client.embed("second")
    with pytest.raises(ModelUnavailable, match="预算"):
        await EmbeddingClient(s, transport=transport, token_counter=len).embed("third")
    assert client.budget()["remaining"] == 0


async def test_mock_is_explicit_and_never_real_fallback(tmp_path):
    s = config(tmp_path, mock=True)
    with pytest.raises(ModelUnavailable, match="显式注入"):
        await EmbeddingClient(s, token_counter=len).embed("test")

    async def mock(texts):
        return np.ones((len(texts), 1024))

    test_client = EmbeddingClient(s, token_counter=len, mock_embed=mock)
    assert (await test_client.embed("test")).shape == (1, 1024)
    assert not test_client.events
    s.embed_mode = "real"
    client = EmbeddingClient(
        s,
        token_counter=len,
        mock_embed=lambda _: pytest.fail("No fallback"),
        transport=httpx.MockTransport(lambda _: httpx.Response(401)),
    )
    with pytest.raises(EmbeddingError):
        await client.embed("test")
