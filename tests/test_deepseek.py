"""Offline tests use HTTP MockTransport; they are never evidence of real inference."""

import asyncio
import json

import httpx
import pytest
import pymupdf
from fastapi.testclient import TestClient

from backend.budget import TokenBudget
from backend.config import ROOT, Settings
from backend.embedding import ModelUnavailable
from backend.embedding import EmbeddingClient
from backend.llm import DeepSeekClient, LLMError
from backend.models import Provider
from backend.main import create_app
from backend.pilot import authorize, graph_settings, make_plan
from backend.rag import RAGService
from backend.store import Store
from scripts.deepseek_pilot import extraction_prompts, mechanism_check
from tests.test_core import pdf_bytes
from tests.test_official_lightrag import FixtureProvider


def configured(tmp_path):
    s = Settings(root=ROOT, data_dir=tmp_path / "data")
    s.enabled, s.max_calls = True, 8
    s.llm_url, s.llm_model, s.llm_provider = "https://api.deepseek.com", "deepseek-flash", "DeepSeek"
    s.llm_key, s.embed_key = "unit-llm-secret", "unit-embedding-secret"
    s.llm_input_price, s.llm_output_price, s.llm_cache_price = 0.30, 1.20, 0.006
    s.llm_retries, s.llm_interval = 0, 0
    return s


def payload(content="这是离线测试响应", finish="stop"):
    return {
        "model": "deepseek-flash",
        "system_fingerprint": "fixture-fingerprint",
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 4,
            "prompt_cache_hit_tokens": 8,
            "prompt_cache_miss_tokens": 2,
        },
    }


async def test_deepseek_non_thinking_native_extraction_and_keywords(tmp_path):
    bodies = []

    def handler(request):
        body = json.loads(request.content)
        bodies.append(body)
        if body.get("response_format"):
            return httpx.Response(
                200, json=payload('{"high_level_keywords":["预训练"],"low_level_keywords":["BERT"]}')
            )
        return httpx.Response(200, json=payload())

    client = DeepSeekClient(configured(tmp_path), transport=httpx.MockTransport(handler))
    assert await client.llm("解释课件", _priority=5, hashing_kv="not-a-wire-parameter")
    await client.llm("keywords json", response_format={"type": "json_object"})
    assert bodies[0]["thinking"] == {"type": "disabled"} and bodies[0]["max_tokens"] == 4096
    assert "_priority" not in bodies[0] and "response_format" not in bodies[0]
    assert bodies[1]["response_format"] == {"type": "json_object"}
    assert client.events[0]["estimated_cost"] == pytest.approx(0.000005448)
    assert client.status()["connected"] and client.events[0]["system_fingerprint"] == "fixture-fingerprint"


def test_local_env_llm_key_and_distinct_credentials(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "LLM_API_KEY=file-key\nEMBEDDING_API_KEY=embedding-key\nLLM_BASE_URL=https://api.deepseek.com\nLLM_MODEL=deepseek-flash\n",
        "utf-8",
    )
    monkeypatch.setenv("LLM_API_KEY", "wrong-process-key")
    s = Settings(root=tmp_path)
    assert s.llm_key == "file-key" and s.embed_key == "embedding-key"
    s.llm_key = s.embed_key
    assert any("必须不同" in item for item in s.llm_missing)


async def test_llm_independent_of_disabled_embedding_and_authorization_required(tmp_path):
    s = configured(tmp_path)
    s.embed_enabled = False
    client = DeepSeekClient(s, transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload())))
    assert await client.llm("independent")
    production = DeepSeekClient(s)
    with pytest.raises(ModelUnavailable, match="授权"):
        production.require()
    s.llm_key = ""
    with pytest.raises(ModelUnavailable, match="LLM_API_KEY"):
        client.require()


@pytest.mark.parametrize(
    "status,attempts", [(400, 1), (401, 1), (402, 1), (403, 1), (404, 1), (429, 2), (500, 2)]
)
async def test_http_errors_bounded_and_redacted(tmp_path, status, attempts):
    s = configured(tmp_path)
    s.llm_retries = 1
    client = DeepSeekClient(
        s,
        transport=httpx.MockTransport(
            lambda r: httpx.Response(status, json={"error": s.llm_key}, headers={"retry-after": "0"})
        ),
    )
    with pytest.raises(LLMError) as error:
        await client.llm("test failure")
    assert len(client.events) == attempts
    assert s.llm_key not in str(error.value)
    assert s.llm_key not in (s.data_dir / "telemetry.jsonl").read_text("utf-8")
    assert client.ledger.status()["unknown_usage_requests"] == attempts


@pytest.mark.parametrize(
    "response",
    [
        payload(" "),
        payload("truncated", "length"),
        {**payload(), "model": "other-model"},
        {"model": "deepseek-flash", "choices": []},
    ],
)
async def test_invalid_output_not_success(tmp_path, response):
    client = DeepSeekClient(
        configured(tmp_path), transport=httpx.MockTransport(lambda r: httpx.Response(200, json=response))
    )
    with pytest.raises(LLMError):
        await client.llm("input")
    assert not client.status()["connected"]


async def test_whitespace_keyword_json_rejected(tmp_path):
    client = DeepSeekClient(
        configured(tmp_path), transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload("{}")))
    )
    with pytest.raises(LLMError, match="JSON"):
        await client.llm("json", keyword_extraction=True)


async def test_stream_usage_and_incomplete_stream(tmp_path):
    data = [
        {
            "model": "deepseek-flash",
            "choices": [
                {"delta": {"reasoning_content": "do-not-display", "content": "证据"}, "finish_reason": None}
            ],
        },
        {"model": "deepseek-flash", "choices": [{"delta": {}, "finish_reason": "stop"}]},
        {"model": "deepseek-flash", "choices": [], "usage": payload()["usage"]},
    ]
    text = "".join("data: " + json.dumps(row, ensure_ascii=False) + "\n\n" for row in data)
    client = DeepSeekClient(
        configured(tmp_path),
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text=text + "data: [DONE]\n\n")),
    )
    stream = await client.llm("question", stream=True)
    assert "".join([t async for t in stream]) == "证据"
    assert client.events[-1]["input_tokens"] == 10
    client.transport = httpx.MockTransport(lambda r: httpx.Response(200, text=text))
    stream = await client.llm("question", stream=True)
    with pytest.raises(LLMError, match="意外结束"):
        _ = [t async for t in stream]


async def test_timeout_cancel_and_token_cap_survive_restart(tmp_path):
    s = configured(tmp_path)
    s.llm_output_cap = s.llm_max_output

    def timeout(request):
        raise httpx.ReadTimeout("secret must not be logged")

    client = DeepSeekClient(s, transport=httpx.MockTransport(timeout))
    with pytest.raises(LLMError, match="超时"):
        await client.llm("timeout")
    second = DeepSeekClient(s, transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload())))
    with pytest.raises(ModelUnavailable, match="预算"):
        await second.llm("would exceed reserved output tokens")
    assert second.ledger.status()["requests"] == 1
    other = configured(tmp_path / "cancel")

    async def cancel(request):
        raise asyncio.CancelledError()

    client = DeepSeekClient(other, transport=httpx.MockTransport(cancel))
    with pytest.raises(asyncio.CancelledError):
        await client.llm("cancel")
    assert client.events[-1]["error"] == "cancelled"


def test_persistent_budget_concurrency_caps_and_immutable_profile(tmp_path):
    caps = {"requests": 2, "input_tokens": 100, "output_tokens": 20, "cost": 0.1}
    path = tmp_path / "budget.sqlite"
    first = TokenBudget(path, "campaign", caps)
    token = first.reserve(50, 10, 0.05)
    other = TokenBudget(path, "campaign", caps)
    with pytest.raises(ModelUnavailable, match="并发"):
        other.reserve(1, 1, 0.001)
    first.finish(token, {"input_tokens": None, "output_tokens": None, "estimated_cost": None})
    with pytest.raises(ModelUnavailable, match="预算"):
        other.reserve(51, 1, 0.001)
    changed = TokenBudget(path, "campaign", {**caps, "requests": 999})
    with pytest.raises(ModelUnavailable, match="固定"):
        changed.reserve(1, 1, 0.001)


async def test_input_guard_no_network(tmp_path):
    s = configured(tmp_path)
    s.llm_max_input = 200
    client = DeepSeekClient(s, transport=httpx.MockTransport(lambda r: pytest.fail("network not expected")))
    with pytest.raises(ValueError):
        await client.llm("空" * 1000)
    assert client.ledger.status()["requests"] == 0


async def test_official_extraction_prompt_parser_contract(tmp_path):
    system, prompt = extraction_prompts("BERT 使用 Transformer 编码器。这是离线解析契约的合成文本。")
    assert "<|#|>" in system and "<|COMPLETE|>" in prompt
    raw = "entity<|#|>BERT<|#|>Method<|#|>Fixture entity.\nentity<|#|>Transformer<|#|>Method<|#|>Fixture entity.\nrelation<|#|>BERT<|#|>Transformer<|#|>encoder<|#|>Fixture relation.\n<|COMPLETE|>"
    client = DeepSeekClient(
        configured(tmp_path), transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload(raw)))
    )
    text = await client.llm(prompt, system_prompt=system)
    from lightrag.operate import _process_extraction_result

    nodes, edges = await _process_extraction_result(text, "fixture-chunk", 0)
    assert set(nodes) == {"BERT", "Transformer"} and len(edges) == 1
    client.transport = httpx.MockTransport(
        lambda r: httpx.Response(200, json=payload("entity only, no completion"))
    )
    with pytest.raises(LLMError, match="完成标记"):
        await client.llm(prompt, system_prompt=system)


def test_scope_plan_authorization_and_old_embedding_quota_isolation(tmp_path):
    s = configured(tmp_path)
    store = Store(s.data_dir)
    source = tmp_path / "source.pdf"
    pdf = pymupdf.open()
    for page in (1, 2, 3):
        pdf.new_page().insert_text((40, 50), f"Fixture physical page {page}: Transformer uses attention.")
    source.write_bytes(pdf.tobytes())
    pdf.close()
    doc = store.register(source)
    store.parse_document(doc["id"])
    s.embed_model = "offline-fixture-embedding"
    s.kg_scope = {
        "id": "fixture-scope",
        "pages": [{"document_id": doc["id"], "page": p} for p in (1, 2, 3)],
        "questions": [{"question": "fixture question"}] * 5,
        "modes": ["naive", "local", "global", "hybrid", "mix"],
    }
    plan = make_plan(s, store)
    assert plan["chunk_count"] == 3
    with pytest.raises(ModelUnavailable):
        authorize(s, store, "build")
    grant = {
        **{k: plan[k] for k in ("plan_hash", "index_id", "llm_spec", "llm_caps", "embedding_caps")},
        "approved": True,
        "actions": ["build"],
    }
    s.llm_authorization.write_text(json.dumps(grant), "utf-8")
    assert authorize(s, store, "build")["plan_hash"] == plan["plan_hash"]
    with pytest.raises(ModelUnavailable):
        authorize(s, store, "query")
    s.overlap += 1
    with pytest.raises(ModelUnavailable):
        authorize(s, store, "build")
    stage3 = graph_settings(s)
    assert stage3.embed_budget_id != s.embed_budget_id
    assert not stage3.embed_enabled


def test_citation_and_mechanism_checks():
    citations = [{"document_id": "real-id", "page_start": 20, "page_end": 20}]
    RAGService.validate_citations("结论 [SOURCE document=real-id pages=20-20]", citations)
    with pytest.raises(ValueError, match="来源页码"):
        RAGService.validate_citations("结论 [SOURCE document=fake-id pages=99-99]", citations)
    with pytest.raises(ValueError, match="缺少"):
        RAGService.validate_citations("没有引用的结论", citations)
    assert mechanism_check("naive", {"chunks": [1]})
    assert not mechanism_check("global", {"chunks": [1], "entities": [1]})


def test_web_pending_status_and_scope_without_paid_calls(tmp_path):
    s = configured(tmp_path)
    s.enabled = False
    with TestClient(create_app(s)) as browser:
        status = browser.get("/api/models/status").json()
        assert status["llm"]["connected"] is False and status["llm"]["budget"]["requests"] == 0
        assert not status["graph_query_available"]
        assert (
            browser.post("/api/chat", json={"question": "为什么", "retrieval": "lightrag"}).status_code == 409
        )
        assert browser.get("/api/graph").json()["nodes"] == []
        assert s.llm_key not in json.dumps(status)


async def test_official_core_five_modes_through_deepseek_adapter_with_mock_http(tmp_path):
    s = configured(tmp_path)
    s.max_calls, s.embed_dim, s.embed_model, s.embed_mode = 30, 32, "fixture-only", "mock"
    store = Store(s.data_dir)
    source = tmp_path / "fixture.pdf"
    source.write_bytes(
        pdf_bytes("HMM and CRF are sequence models. Synthetic test data, not course evidence.")
    )
    doc = store.register(source)
    store.parse_document(doc["id"])
    seen = []
    raw = (
        "entity<|#|>HMM<|#|>Method<|#|>HMM is a sequence model.\n"
        "entity<|#|>CRF<|#|>Method<|#|>CRF is a sequence model.\n"
        "relation<|#|>HMM<|#|>CRF<|#|>sequence models<|#|>Fixture relationship.\n<|COMPLETE|>"
    )

    def handler(request):
        body = json.loads(request.content)
        seen.append(body)
        assert body["thinking"] == {"type": "disabled"}
        if body.get("response_format"):
            text = '{"high_level_keywords":["sequence models"],"low_level_keywords":["HMM","CRF"]}'
        elif any("Knowledge Graph Specialist" in m["content"] for m in body["messages"]):
            text = raw
        else:
            text = f"离线契约回答 [SOURCE document={doc['id']} pages=1-1]"
        return httpx.Response(200, json=payload(text))

    client = DeepSeekClient(s, transport=httpx.MockTransport(handler))
    embedding = EmbeddingClient(s, token_counter=len, mock_embed=FixtureProvider().embed)
    provider = Provider(s, llm_client=client, embedding_client=embedding)
    service = RAGService(s, store, provider)
    try:
        await service.index(doc["id"])
        before = await service.quality()
        assert before["entities"] == 2 and before["relationships"] == 1
        assert before["traceable_relationships"] == 1 and before["invalid_relationships"] == 0
        for mode in ["naive", "local", "global", "hybrid", "mix"]:
            result = await service.query("Compare HMM and CRF sequence models", mode)
            assert mechanism_check(mode, result["data"])
            service.validate_citations(result["answer"], result["citations"])
        await service.close()
        service.instance = None
        after = await service.quality()
        assert after["entities"] == before["entities"] and after["relationships"] == before["relationships"]
        assert seen and any(b.get("response_format") for b in seen)
    finally:
        await service.close()


async def test_live_deepseek_opt_in(request):
    if not request.config.getoption("--run-live-deepseek"):
        pytest.skip("Requires explicit --run-live-deepseek, local key and matching approved pilot budget")
    s = Settings()
    s.enabled = True
    store = Store(s.data_dir)
    authorize(s, store, "diagnostics")
    source = next(p for p in store.pages("c2a94755bf8706ff1bc4568b") if p["page"] == 43)
    client = DeepSeekClient(s)
    text = await client.llm("用一句话概括以下课件内容：\n" + source["text"])
    assert text.strip() and client.events[-1]["response_model"] == "deepseek-flash"
