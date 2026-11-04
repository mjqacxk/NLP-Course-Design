"""Opt-in real-model runner. Pending candidates cannot silently become gold labels."""

import argparse
import asyncio
import hashlib
import json
import platform
import random
import statistics
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT, Settings
from backend.models import ModelUnavailable, operation_id
from backend.rag import MODES
from backend.store import Store
from research.metrics import answer_metrics, retrieval_metrics
from backend.quality import fingerprint
from backend.parsing import digest
from research.experiment_service import experiment_settings, campaign_plan, ExperimentService


def load_dataset(path):
    records = [json.loads(line) for line in path.read_text("utf-8-sig").splitlines() if line.strip()]
    ids = [r["id"] for r in records]
    if len(ids) != len(set(ids)) or len({r["question"] for r in records}) != len(records):
        raise ValueError("评测集存在重复 ID 或问题")
    for row in records:
        if row.get("review_status") != "approved" or not row.get("reviewer") or not row.get("reviewed_at"):
            raise ValueError(f"{row['id']} 尚未完成人工审核，不能用于效果实验")
        if not row.get("reference_answer"):
            raise ValueError(f"{row['id']} 缺少审核后的参考答案")
        if row["question_type"] != "unanswerable" and not row.get("gold_evidence"):
            raise ValueError(f"{row['id']} 缺少人工确认的金标准证据")
    if not records:
        raise ValueError("评测集为空")
    return records


def validate_evidence(records, store):
    for row in records:
        for evidence in row.get("gold_evidence", []):
            pages = store.rows(
                "SELECT text FROM pages WHERE document_id=? AND page=?",
                (evidence["document_id"], evidence["page"]),
            )
            if not pages or evidence.get("quote", "") not in pages[0]["text"] or not evidence.get("quote"):
                raise ValueError(f"{row['id']} 的证据与当前语料不匹配")


def validate_scope(records, store, settings):
    """Evaluate against the actual indexed physical pages, not every imported PDF."""
    scope = {(p["document_id"], p["page"]) for p in (settings.kg_scope or {}).get("pages", [])}
    if not scope:
        raise ValueError("实验必须冻结具体索引页面范围")
    docs = sorted({d for d, _ in scope})
    for doc_id in docs:
        doc = store.document(doc_id)
        if digest(Path(doc["path"])) != doc["sha256"]:
            raise ValueError("语料源文件哈希已改变")
        state = store.rows(
            "SELECT status FROM index_documents WHERE index_id=? AND document_id=?",
            (settings.index_id, doc_id),
        )
        if not state or state[0]["status"] != "ready":
            raise ValueError("实验范围尚未全部建立索引")
    for row in records:
        if row["question_type"] == "unanswerable":
            if not row.get("scope_absence_confirmed") or row.get("review_scope") != fingerprint(
                sorted(scope)
            ):
                raise ValueError("拒答题必须在当前完整索引范围内人工确认无证据")
        for evidence in row.get("gold_evidence", []):
            if (evidence["document_id"], evidence["page"]) not in scope:
                raise ValueError(f"{row['id']} 的金标准证据不在当前索引范围")
            chunks = store.rows(
                """SELECT text FROM chunk_sources WHERE index_id=? AND document_id=?
                AND page_start<=? AND page_end>=?""",
                (settings.index_id, evidence["document_id"], evidence["page"], evidence["page"]),
            )
            if not any(evidence["quote"] in c["text"] for c in chunks):
                raise ValueError("金标准摘录未完整保留在实际索引块中，请缩小摘录或修正分块")
            doc = store.document(evidence["document_id"])
            if evidence.get("source_sha256") and evidence["source_sha256"] != doc["sha256"]:
                raise ValueError("审核后的源文件版本不匹配")
    return [{"id": doc_id, "sha256": store.document(doc_id)["sha256"]} for doc_id in docs]


def summarize(rows):
    result = {}
    for mode in MODES:
        all_values = [r for r in rows if r.get("mode") == mode]
        values = [r for r in rows if r.get("mode") == mode and r.get("status") == "success"]
        if not all_values:
            continue
        stats = {
            "n_success": len(values),
            "n_failed": sum(r.get("mode") == mode and r.get("status") == "error" for r in rows),
        }
        for key in [
            "elapsed_s",
            "recall_at_k",
            "precision_at_k",
            "mrr_at_k",
            "ndcg_at_k",
            "exact_match",
            "token_f1",
            "input_tokens",
            "output_tokens",
            "api_calls",
            "estimated_cost",
            "human_accuracy",
            "faithfulness",
            "answer_relevance",
            "citation_accuracy",
            "unsupported_answer",
        ]:
            observed = [r[key] for r in values if r.get(key) is not None]
            stats[key] = statistics.mean(observed) if observed else None
            stats[key + "_n"] = len(observed)
        delays = sorted(r["elapsed_s"] for r in values)

        def percentile(q):
            if not delays:
                return None
            p = (len(delays) - 1) * q
            a = int(p)
            return delays[a] + (delays[min(a + 1, len(delays) - 1)] - delays[a]) * (p - a)

        stats["latency_p50_s"], stats["latency_p95_s"] = percentile(0.5), percentile(0.95)
        currencies = {c for row in all_values for c in row.get("estimated_cost_by_currency", {})}
        stats["total_estimated_cost_by_currency"] = {
            c: sum(row.get("estimated_cost_by_currency", {}).get(c, 0) for row in all_values)
            if all(row.get("estimated_cost_by_currency", {}).get(c, 0) is not None for row in all_values)
            else None
            for c in currencies
        }
        for field in ("api_calls", "llm_requests", "embedding_requests", "input_tokens", "output_tokens"):
            observed = [row.get(field, 0) if row.get("api_calls") != 0 else 0 for row in all_values]
            stats["total_" + field] = sum(observed) if all(v is not None for v in observed) else None
        result[mode] = stats
    return result


async def run(args):
    dataset = args.dataset.resolve()
    records = load_dataset(dataset)
    s = Settings()
    if getattr(args, "profile", "pilot") == "expansion":
        from backend.expansion import expansion_settings

        s = expansion_settings(s, enabled=args.allow_model_calls)
    store = Store(s.data_dir)
    validate_evidence(records, store)
    corpus = validate_scope(records, store, s)
    s = experiment_settings(s, len(records) * len(args.modes) * args.repeats, args.allow_model_calls)
    plan = {
        "dataset": str(dataset),
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "run_type": "real_model",
        "corpus": corpus,
        "index_id": s.index_id,
        "index_spec": s.index_spec,
        "top_k_entities_relations": s.top_k,
        "chunk_top_k": s.chunk_top_k,
        "max_total_tokens": s.context_tokens,
        "temperature": 0,
        "rerank": False,
        "repeats": args.repeats,
        "seed": args.seed,
        "modes": args.modes,
        "python": platform.python_version(),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "judging": "No LLM judge. Human scores imported separately; EM/F1 are lexical only.",
        "order": "Question-mode pairs randomized independently per repeat; cache disabled.",
    }
    from backend.rag import GROUNDING

    plan.update(
        prompt_sha256=fingerprint(GROUNDING),
        scope=s.kg_scope,
        offline_build_cost="Report separately from construction ledger; graph cost is not charged only to mix.",
        ranking_unit="unique physical source page in official returned-chunk order; binary relevance nDCG",
        unanswerable_scoring="No retrieval or lexical metric; human refusal assessment only",
    )
    plan["code_hashes"] = {
        name: digest(ROOT / name)
        for name in [
            "research/run_experiments.py",
            "research/experiment_service.py",
            "research/metrics.py",
            "backend/rag.py",
            "backend/llm.py",
            "backend/embedding.py",
        ]
    }
    plan["raw_index_hashes"] = {
        str(p.relative_to(s.data_dir)): digest(p)
        for p in (s.data_dir / "indexes" / s.index_id).rglob("*")
        if p.is_file()
    }
    campaign = campaign_plan(s, plan)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text("utf-8"))
        for key in [
            "dataset_sha256",
            "corpus",
            "index_id",
            "repeats",
            "seed",
            "modes",
            "top_k_entities_relations",
            "chunk_top_k",
            "max_total_tokens",
            "prompt_sha256",
            "scope",
        ]:
            if previous[key] != plan[key]:
                raise ValueError(f"已有实验配置不匹配 ({key})，请选择新输出目录")
    else:
        manifest_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), "utf-8")
    (output / "campaign_proposal.json").write_text(
        json.dumps(campaign, ensure_ascii=False, indent=2), "utf-8"
    )
    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "validated_plan_only",
                    "questions": len(records),
                    "planned_queries": len(records) * len(args.modes) * args.repeats,
                },
                ensure_ascii=False,
            )
        )
        return
    if not args.allow_model_calls:
        raise ModelUnavailable("真实实验须显式传入 --allow-model-calls，并在 .env 中设定调用上限")
    service = ExperimentService(s, store, campaign)
    # Stage-four build grants permit build only; experiments need separate explicit authorization.
    service.authorize("query")
    service.provider.require()
    raw = output / "raw.jsonl"
    rows = [json.loads(line) for line in raw.read_text("utf-8").splitlines()] if raw.exists() else []
    finished = {(r["question_id"], r["mode"], r["repeat"]) for r in rows}
    rng = random.Random(args.seed)
    try:
        for repeat in range(args.repeats):
            jobs = [(row, mode) for row in records for mode in args.modes]
            rng.shuffle(jobs)
            for row, mode in jobs:
                key = (row["id"], mode, repeat)
                if key in finished:
                    continue
                start = time.perf_counter()
                result = {
                    "question_id": row["id"],
                    "question": row["question"],
                    "question_type": row["question_type"],
                    "mode": mode,
                    "repeat": repeat,
                    "status": "success",
                }
                try:
                    operation_id.set("experiment-attempt-" + uuid.uuid4().hex)
                    answer = await service.query(row["question"], mode)
                    citations = answer["citations"]
                    retrieved = [
                        f"{c['document_id']}:{p}"
                        for c in citations
                        for p in range(c["page_start"], c["page_end"] + 1)
                    ]
                    relevant = [f"{e['document_id']}:{e['page']}" for e in row.get("gold_evidence", [])]
                    result.update(
                        answer_metrics(
                            answer["answer"],
                            row["reference_answer"] if row["question_type"] != "unanswerable" else "",
                        )
                    )
                    result.update(retrieval_metrics(retrieved, relevant, s.chunk_top_k))
                    result.update(service.provider.usage(answer["operation_id"]))
                    result.update(
                        {
                            "answer": answer["answer"],
                            "retrieved_pages": list(dict.fromkeys(retrieved)),
                            "citations": citations,
                            "retrieval": answer["data"],
                            "metadata": answer["metadata"],
                            "human_accuracy": None,
                            "faithfulness": None,
                            "answer_relevance": None,
                            "citation_accuracy": None,
                            "unsupported_answer": None,
                            "error_category": None,
                        }
                    )
                except Exception as exc:
                    result.update(service.provider.usage(operation_id.get()))
                    result.update({"status": "error", "error": type(exc).__name__, "message": str(exc)})
                result["elapsed_s"] = time.perf_counter() - start
                with raw.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(result, ensure_ascii=False) + "\n")
                rows.append(result)
                print(f"{row['id']} {mode} repeat={repeat}: {result['status']}", flush=True)
                if result["status"] == "error":
                    raise ModelUnavailable("实验错误已保存；停止后续调用。已记录任务不会自动重付费重试。")
                if service.provider.attempts >= s.max_calls:
                    raise ModelUnavailable("实验达到持久化调用上限，结果已保存")
    finally:
        await service.close()
        (output / "summary.json").write_text(
            json.dumps(summarize(rows), ensure_ascii=False, indent=2), "utf-8"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=ROOT / "research/datasets/candidates.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "research/runs/course-v1")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-model-calls", action="store_true")
    parser.add_argument("--profile", choices=["pilot", "expansion"], default="pilot")
    arguments = parser.parse_args()
    if arguments.repeats < 1:
        parser.error("repeats must be positive")
    try:
        asyncio.run(run(arguments))
    except (ValueError, ModelUnavailable) as exc:
        parser.exit(2, str(exc) + "\n")
