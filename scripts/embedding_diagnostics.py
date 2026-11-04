"""Explicitly authorized, bounded BGE-M3 pilot. Default invocation makes no API calls."""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT, Settings
from backend.context import operation_id
from backend.embedding import EmbeddingClient, EmbeddingError, ModelUnavailable
from backend.semantic import SemanticService, atomic_json
from backend.store import Store

BASIC = "Transformer 使用自注意力机制处理序列信息。"
BATCH = [
    "Transformer 使用自注意力机制处理序列。",
    "BERT 建立在 Transformer 编码器结构之上。",
    "数据库中的 B+ 树是一种索引结构。",
]
SIMILARITY_QUESTION = "BERT 与 Transformer 有什么关系？"


def cosine(vector, matrix):
    return matrix @ vector / (np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector))


def usage_summary(events):
    known = [e["input_tokens"] for e in events if e["input_tokens"] is not None]
    costs = [e["estimated_cost"] for e in events if e["estimated_cost"] is not None]
    return {
        "api_attempts": len(events),
        "successful_requests": sum(e["error"] is None for e in events),
        "retry_attempts": sum(e["retry"] > 0 for e in events),
        "failed_attempts": sum(e["error"] is not None for e in events),
        "input_tokens": sum(known) if len(known) == len(events) else None,
        "known_input_tokens": sum(known),
        "estimated_cost_cny": sum(costs) if len(costs) == len(events) else None,
    }


async def run(args):
    s = Settings()
    store = Store(s.data_dir)
    scope = json.loads((ROOT / "config/embedding_pilot.json").read_text("utf-8"))
    client = EmbeddingClient(s)
    service = SemanticService(s, store, client)
    plan = service.plan(scope)
    synthetic = [
        BASIC,
        *BATCH,
        BATCH[1],
        SIMILARITY_QUESTION,
        *[q["question"] for q in scope["queries"]],
        SIMILARITY_QUESTION,
    ]
    local_tokens = plan["local_tokens"] + sum(client.count_tokens(t) for t in synthetic)
    plan = {
        **plan,
        "provider": s.embed_provider,
        "model": s.embed_model,
        "dimension": s.embed_dim,
        "token_limit": s.embed_token_limit,
        "estimated_local_input_tokens": local_tokens,
        "planned_success_requests": 8,
        "planned_diagnostic_texts": len(synthetic),
        "maximum_attempts_all_processes": s.embed_max_calls,
        "public_input_price_cny_per_million": s.embed_price,
        "estimated_public_price_cost_cny": local_tokens * s.embed_price / 1e6
        if s.embed_price is not None
        else None,
        "price_source": "https://www.siliconflow.cn/pricing",
        "price_checked_date": "2026-10-30",
        "scope_limit": "Eight selected pages; no graph, no LLM, no full evaluation",
        "missing_configuration": s.embedding_missing,
        "calls_enabled": s.embed_enabled,
        "budget": client.budget(),
        "token_count_note": "Pinned local tokenizer estimate; billing uses response usage.",
    }
    out = ROOT / "research/embedding"
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "plan.json", plan)
    print(json.dumps({k: v for k, v in plan.items() if k != "spec"}, ensure_ascii=False, indent=2))
    if not args.allow_model_calls:
        print("Plan only. No model API called.")
        return
    if (
        s.embed_provider != "SiliconFlow"
        or s.embed_model != "BAAI/bge-m3"
        or s.embed_url != "https://api.siliconflow.cn/v1"
    ):
        raise ValueError("本次授权限定 SiliconFlow / BAAI/bge-m3 / api.siliconflow.cn，不替换模型")
    if s.embed_price is None:
        raise ModelUnavailable("未确认价格，已保存无费用计划；未发起请求")
    report_path = out / "results.json"
    previous = json.loads(report_path.read_text("utf-8")) if report_path.exists() else None
    if report_path.exists() and json.loads(report_path.read_text("utf-8")).get("status") == "passed":
        print("Successful pilot already exists; not automatically repeating paid-capable requests.")
        return
    client.require()
    if (out / "started.json").exists() and not args.resume:
        raise ModelUnavailable("已有试点执行记录，未自动重复；检查原始结果和预算后显式使用 --resume")
    if previous:
        history = out / "attempts"
        history.mkdir(exist_ok=True)
        atomic_json(history / f"attempt-{len(list(history.glob('*.json')))+1}.json", previous)
    atomic_json(out / "started.json", {"budget_id": s.embed_budget_id, "scope_id": scope["id"]})
    report = {
        "status": "running",
        "mode": "real",
        "provider": s.embed_provider,
        "model": s.embed_model,
        "dimension": s.embed_dim,
        "knowledge_graph": "not_built",
        "llm_calls": 0,
        "steps": {},
        "comparisons": [],
    }
    started = time.perf_counter()
    try:
        operation_id.set("embedding-connectivity")
        basic_start = time.perf_counter()
        if previous and previous.get("steps", {}).get("basic", {}).get("status") == "passed":
            report["steps"]["basic"] = {**previous["steps"]["basic"], "reused_previous_observation": True}
        else:
            vector = await client.embed(BASIC)
            report["steps"]["basic"] = {
                "status": "passed", "dimension": vector.shape[1],
                "all_finite": bool(np.isfinite(vector).all()),
                "latency_s": time.perf_counter() - basic_start,
                "response_model": client.events[-1]["response_model"], "usage": client.events[-1]["input_tokens"],
            }
        batch = await client.embed(BATCH)
        probe = (await client.embed(BATCH[1]))[0]
        report["steps"]["batch"] = {
            "status": "passed",
            "shape": list(batch.shape),
            "order_probe_max_abs_error": float(np.max(np.abs(probe - batch[1]))),
            "response_indices_validated": True,
            "probe_cosine": float(cosine(probe, batch[[1]])[0]),
            "probe_cosines_abc": [float(v) for v in cosine(probe, batch)],
            "probe_nearest_input_index": int(np.argmax(cosine(probe, batch))),
            "criterion": "Returned indices form a permutation; same-input B probe cosine >= .999 and nearest to B. Element equality is not assumed.",
        }
        if cosine(probe, batch[[1]])[0] < .999 or int(np.argmax(cosine(probe, batch))) != 1:
            report["steps"]["batch"]["status"] = "failed"
            raise EmbeddingError("同文本探针方向不一致或未匹配到 B，需要核查批量索引与服务数值稳定性")
        invalid_rejected = False
        before = len(client.events)
        try:
            await client.embed(["valid", " "])
        except ValueError:
            invalid_rejected = True
        report["steps"]["empty_input"] = {
            "rejected_locally": invalid_rejected,
            "api_attempts": len(client.events) - before,
        }
        queries = [SIMILARITY_QUESTION, *[q["question"] for q in scope["queries"]]]
        query_vectors = await client.embed(queries)
        similarities = cosine(query_vectors[0], batch)
        report["steps"]["similarity"] = {
            "question": SIMILARITY_QUESTION,
            "scores": [{"label": label, "cosine": float(score)} for label, score in zip("ABC", similarities)],
            "ranking": ["ABC"[i] for i in np.argsort(-similarities)],
            "expected_ranking_enforced": False,
        }
        report["index"] = await service.build(scope, resume=args.resume)
        reloaded = SemanticService(s, store, client)
        for question, query_vector in zip(scope["queries"], query_vectors[1:]):
            semantic = reloaded.retrieve(query_vector, 5)
            all_lexical = store.search(question["question"], 1000)
            lexical = all_lexical[:5]
            # Compare the same eight-page corpus to avoid corpus-scope confounding.
            allowed = {(p["document_id"], p["page"]) for p in scope["pages"]}
            constrained_lexical = [h for h in all_lexical if (h["document_id"], h["page"]) in allowed][:5]
            report["comparisons"].append(
                {
                    **question,
                    "semantic": semantic,
                    "lexical_same_pages": constrained_lexical,
                    "lexical_full_course_reference": lexical,
                    "gold_relevance": None,
                    "interpretation": "Diagnostic rankings only; score scales are not comparable.",
                }
            )
        report["steps"]["persistence"] = {
            "status": "passed",
            "reloaded_count": report["index"]["chunk_count"],
            "query_dimension": len(query_vectors[0]),
        }
        wrapped = client.official_function()
        wrapped_vector = await wrapped([SIMILARITY_QUESTION])
        report["steps"]["lightrag_embedding_interface"] = {
            "status": "passed",
            "official_wrapper": "lightrag.utils.EmbeddingFunc",
            "shape": list(wrapped_vector.shape),
            "graph_indexed": False,
        }
        report["status"] = "passed"
    except (EmbeddingError, ModelUnavailable, ValueError) as exc:
        report.update({"status": "failed", "error": str(exc)})
        raise
    finally:
        report["elapsed_s"] = time.perf_counter() - started
        report["usage"] = usage_summary(client.events)
        report["events"] = client.events
        atomic_json(report_path, report)
        print(
            json.dumps(
                {"status": report["status"], "usage": report["usage"], "elapsed_s": report["elapsed_s"]},
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-model-calls", action="store_true")
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    try:
        asyncio.run(run(arguments))
    except (ModelUnavailable, EmbeddingError, ValueError) as exc:
        parser.exit(2, str(exc) + "\n")
