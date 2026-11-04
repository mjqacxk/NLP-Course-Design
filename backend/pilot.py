"""Scope, source fingerprints and authorization shared by CLI and Web graph paths."""

import copy
import hashlib
import json

from .budget import TokenBudget
from .embedding import EmbeddingClient, ModelUnavailable
from .semantic import SemanticService, identity


def graph_settings(settings):
    s = copy.copy(settings)
    s.embed_enabled = settings.kg_embedding_enabled
    s.embed_budget_id = settings.kg_embedding_budget_id
    s.embed_max_calls = settings.kg_embedding_max_calls
    s.embed_concurrency = 1
    return s


def graph_embedding(settings):
    caps = {
        "requests": settings.embed_max_calls,
        "input_tokens": settings.kg_embedding_token_cap,
        "output_tokens": 0,
        "cost": 0,
        "currency": "CNY",
    }
    ledger = TokenBudget(settings.data_dir / "kg_embedding_tokens.sqlite", settings.embed_budget_id, caps)
    return EmbeddingClient(settings, token_budget=ledger)


def make_plan(settings, store):
    if not settings.kg_scope or not 3 <= len(settings.kg_scope["pages"]) <= 5:
        raise ValueError("图谱试点必须显式限定 3–5 个物理页")
    chunks = SemanticService(settings, store, testing=True).prepare(settings.kg_scope)
    encoder = EmbeddingClient(settings)
    caps = {
        "requests": settings.max_calls,
        "input_tokens": settings.llm_input_cap,
        "output_tokens": settings.llm_output_cap,
        "cost": settings.llm_usd_cap,
        "currency": "USD",
        "input_price": settings.llm_input_price,
        "output_price": settings.llm_output_price,
        "cache_hit_price": settings.llm_cache_price,
    }
    code = {
        name: hashlib.sha256((settings.root / name).read_bytes()).hexdigest()
        for name in [
            "backend/llm.py",
            "backend/rag.py",
            "backend/chunking.py",
            "backend/pilot.py",
            "backend/embedding.py",
            "backend/config.py",
            "backend/budget.py",
            "backend/models.py",
            "scripts/deepseek_pilot.py",
        ]
    }
    core = settings.root / ".venv/Lib/site-packages/lightrag"
    core_hashes = {
        name: hashlib.sha256((core / name).read_bytes()).hexdigest()
        for name in ["lightrag.py", "operate.py", "prompt.py"]
        if (core / name).exists()
    }
    content = {
        "scope": settings.kg_scope,
        "index_id": settings.index_id,
        "llm_spec": settings.llm_spec,
        "embedding_spec": settings.embedding_spec,
        "llm_caps": caps,
        "embedding_caps": {
            "budget_id": settings.kg_embedding_budget_id,
            "requests": settings.kg_embedding_max_calls,
            "input_tokens": settings.kg_embedding_token_cap,
            "price_cny_per_million": settings.embed_price,
        },
        "chunks": [
            {
                k: c[k]
                for k in [
                    "__id__",
                    "document_id",
                    "name",
                    "page_start",
                    "page_end",
                    "document_sha256",
                    "text_sha256",
                ]
            }
            for c in chunks
        ],
        "chunk_count": len(chunks),
        "embedding_chunk_tokens": sum(encoder.count_tokens(c["text"]) for c in chunks),
        "question_mode_pairs": len(settings.kg_scope["questions"]) * len(settings.kg_scope["modes"]),
        "lightrag_version": "1.5.7",
        "project_source_sha256": code,
        "installed_core_sha256": core_hashes,
        "concurrency": 1,
        "max_retries_per_request": settings.llm_retries,
        "entity_extract_max_gleaning": 0,
        "entity_record_limit_per_chunk": 32,
        "entity_limit_per_chunk": 16,
        "price_source": "https://api-docs.deepseek.com/quick_start/pricing/",
        "price_checked_date": "2026-10-30",
        "price_basis": "USD peak rates; input charged as cache miss for conservative planning",
        "expected_llm_requests": {
            "diagnostics": 3,
            "initial_extraction": len(chunks),
            "25_question_mode_pairs": 45,
            "base_total": 3 + len(chunks) + 45,
            "additional": "merge summaries / one bounded retry may add calls; cap stops all excess",
        },
        "estimated_tokens_range": {"input": [50000, 150000], "output": [15000, 60000]},
        "estimated_llm_cost_usd_range": [0.033, 0.117],
        "max_token_cap_cost_usd": (
            settings.llm_input_cap * (settings.llm_input_price or 0)
            + settings.llm_output_cap * (settings.llm_output_price or 0)
        )
        / 1e6,
        "token_reservation": "UTF-8 bytes plus message framing as conservative engineering bound; response usage used when known",
        "authorization": "pending; no new LLM or BGE requests allowed until explicit approval",
    }
    return {**content, "plan_hash": identity(content)}


def authorize(settings, store, action):
    path = settings.llm_authorization
    grant = json.loads(path.read_text("utf-8")) if path.exists() else {}
    if grant.get("approved") is not True:
        raise ModelUnavailable("尚未批准本阶段真实调用，未调用 DeepSeek 或本阶段 BGE-M3")
    plan = make_plan(settings, store)
    if (
        grant.get("approved") is not True
        or grant.get("plan_hash") != plan["plan_hash"]
        or grant.get("index_id") != settings.index_id
        or grant.get("llm_spec") != plan["llm_spec"]
        or grant.get("llm_caps") != plan["llm_caps"]
        or grant.get("embedding_caps") != plan["embedding_caps"]
        or action not in grant.get("actions", [])
    ):
        raise ModelUnavailable("本次 DeepSeek / BGE-M3 试点尚未获得匹配计划的明确授权；未调用模型")
    return plan
