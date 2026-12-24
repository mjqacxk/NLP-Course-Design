"""Fresh-campaign five-mode runner. Planning/replay are free; execution requires new approval."""

import argparse
import asyncio
import copy
import json
import os
import random
import sqlite3
import sys
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import httpx
import psutil

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT
from backend.expansion import expansion_settings
from backend.llm import DeepSeekClient
from backend.embedding import ModelUnavailable
from backend.models import Provider, operation_id
from backend.pilot import graph_embedding
from backend.quality import fingerprint
from backend.rag import RAGService, MODES, GROUNDING
from backend.store import Store, now
from research.metrics import retrieval_metrics
from research.run_experiments import load_dataset, validate_evidence, validate_scope, summarize


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf-8")
    temporary.replace(path)


class RecordingTransport(httpx.AsyncBaseTransport):
    """Capture API request JSON and full response JSON, redacting keys and omitting auth headers."""

    def __init__(self, path, secrets=(), factory=None):
        self.path, self.secrets, self.factory = (
            path,
            [s for s in secrets if s],
            factory or httpx.AsyncHTTPTransport,
        )

    async def handle_async_request(self, request):
        ident = uuid.uuid4().hex
        record = {
            "id": ident,
            "operation_id": operation_id.get(),
            "started_at": now(),
            "url": str(request.url.copy_with(query=None)),
            "method": request.method,
        }

        def clean(text):
            for secret in self.secrets:
                text = text.replace(secret, "[REDACTED]")
            try:
                return json.loads(text)
            except ValueError:
                return text

        record["request_json"] = clean(request.content.decode("utf-8", "replace"))
        try:
            async with self.factory() as transport:
                response = await transport.handle_async_request(request)
                body = await response.aread()
            record.update(
                status_code=response.status_code,
                response_json=clean(body.decode("utf-8", "replace")),
                completed_at=now(),
            )
            return httpx.Response(
                response.status_code,
                # aread() has already decoded transfer content. Retaining gzip and
                # its compressed length would make the outer client decode twice.
                headers={key: value for key, value in response.headers.items()
                         if key.lower() not in {'content-encoding', 'content-length'}},
                content=body, request=request
            )
        except Exception as exc:
            record.update(error=type(exc).__name__, completed_at=now())
            raise
        finally:
            write(self.path / (ident + ".json"), record)


def settings_for(base, queries, enabled=False):
    s = copy.copy(base)
    s.enabled = s.embed_enabled = s.kg_embedding_enabled = enabled
    s.max_calls = max(3, queries * 3)
    s.llm_input_cap = max(32768, queries * 16000)
    s.llm_output_cap = max(4096, queries * 4000)
    s.llm_usd_cap = round(
        (s.llm_input_cap * (s.llm_input_price or 0.3) + s.llm_output_cap * (s.llm_output_price or 1.2)) / 1e6,
        6,
    )
    s.embed_max_calls = s.kg_embedding_max_calls = max(4, queries * 4)
    s.kg_embedding_token_cap = max(8192, queries * 1200)
    s.llm_retries = s.embed_max_retries = 1
    s.llm_budget_id = "stage5-unapproved"
    s.embed_budget_id = "stage5-unapproved-bge"
    s.llm_authorization = s.data_dir / "stage5_experiment_authorization.json"
    return s


def make_campaign(s, records, modes, repeats, seed, kind):
    if not modes or len(modes) != len(set(modes)) or any(mode not in MODES for mode in modes) or repeats < 1:
        raise ValueError("模式必须唯一有效，重复次数必须为正")
    import platform
    from importlib.metadata import version
    from backend.parsing import digest

    index = s.data_dir / "indexes" / s.index_id / s.index_id
    stable_files = [
        "graph_chunk_entity_relation.graphml",
        "vdb_entities.json",
        "vdb_relationships.json",
        "vdb_chunks.json",
        "kv_store_text_chunks.json",
    ]
    manifest = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": {
                name: version(name) for name in ["lightrag-hku", "httpx", "numpy", "networkx", "tokenizers"]
            },
        },
        "run_type": kind,
        "questions": len(records),
        "modes": list(modes),
        "repeats": repeats,
        "seed": seed,
        "dataset_sha256": fingerprint(records),
        "index_id": s.index_id,
        "index_spec": s.index_spec,
        "prompt_version": "course-grounded-v1",
        "prompt_sha256": fingerprint(GROUNDING),
        "temperature": 0,
        "context_tokens": s.context_tokens,
        "entity_tokens": 1500,
        "relation_tokens": 1500,
        "chunk_top_k": s.chunk_top_k,
        "top_k": s.top_k,
        "rerank": False,
        "application_llm_cache": False,
        "llm_spec": s.llm_spec,
        "embedding_spec": s.embedding_spec,
        "scope": s.kg_scope,
        "index_files": {name: digest(index / name) for name in stable_files if (index / name).exists()},
        "code": {
            name: digest(ROOT / name)
            for name in [
                "research/stage5_experiments.py",
                "research/metrics.py",
                "backend/rag.py",
                "backend/llm.py",
                "backend/embedding.py",
            ]
        },
        "llm_caps": {
            "requests": s.max_calls,
            "input_tokens": s.llm_input_cap,
            "output_tokens": s.llm_output_cap,
            "cost": s.llm_usd_cap,
            "currency": "USD",
            "input_price": s.llm_input_price,
            "output_price": s.llm_output_price,
            "cache_hit_price": s.llm_cache_price,
        },
        "embedding_caps": {
            "requests": s.embed_max_calls,
            "input_tokens": s.kg_embedding_token_cap,
            "cost_cny": 0,
        },
        "scope_sha256": fingerprint(sorted((p["document_id"], p["page"]) for p in s.kg_scope["pages"])),
        "offline_build_cost_reference": "research/stage4/real_build_validation.json; original seed cost is additional prior investment",
        "sample_semantics": "Fresh repeat IDs call models; replay/resume reads existing tasks and is not an independent repetition.",
    }
    manifest["plan_hash"] = fingerprint(manifest)[:20]
    s.llm_budget_id = "stage5-" + manifest["plan_hash"] + "-llm"
    s.embed_budget_id = s.kg_embedding_budget_id = "stage5-" + manifest["plan_hash"] + "-bge"
    manifest.update(llm_budget_id=s.llm_budget_id, embedding_budget_id=s.embed_budget_id)
    return manifest


class Service(RAGService):
    def __init__(self, s, store, campaign, output):
        recorder = RecordingTransport(output / "requests", (s.llm_key, s.embed_key))
        embedding = graph_embedding(s)
        embedding.transport = recorder
        super().__init__(
            s,
            store,
            provider=Provider(
                s, llm_client=DeepSeekClient(s, transport=recorder), embedding_client=embedding
            ),
        )
        self.testing = False
        self.campaign = campaign

    def authorize(self, action):
        path = self.s.llm_authorization
        grant = json.loads(path.read_text("utf-8")) if path.exists() else {}
        if (
            action != "query"
            or grant.get("approved") is not True
            or any(grant.get(k) != v for k, v in self.campaign.items())
        ):
            raise ModelUnavailable("第五阶段尚无匹配测试集、索引、代码与独立预算的新授权；不会使用旧额度")


@contextmanager
def run_lock(output):
    with sqlite3.connect(output / "state.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS writer(id INTEGER PRIMARY KEY,pid INTEGER)")
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT pid FROM writer WHERE id=1").fetchone()
        if row and psutil.pid_exists(row[0]):
            raise ModelUnavailable("该实验已有运行进程，并发上限1")
        db.execute("INSERT OR REPLACE INTO writer VALUES (1,?)", (os.getpid(),))
    try:
        yield
    finally:
        with sqlite3.connect(output / "state.sqlite") as db:
            db.execute("DELETE FROM writer WHERE id=1 AND pid=?", (os.getpid(),))


def check_formal(records):
    answerable = [r for r in records if r["question_type"] != "unanswerable"]
    if len(answerable) < 15:
        raise ValueError("正式比较至少需要15道人工批准、当前40页可答问题；当前不足")
    if len({r["question_type"] for r in answerable}) < 3:
        raise ValueError("正式题集需覆盖至少3种问题类型")
    if any(r.get("reviewer_kind") != "human" for r in records):
        raise ValueError("代理/LLM标签不能成为人工金标准")


async def execute(s, store, records, campaign, output, *, service_factory=Service, max_jobs=None):
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text("utf-8")) != campaign:
        raise ValueError("配置改变，不能复用旧结果目录")
    write(manifest, campaign)
    service = service_factory(s, store, campaign, output)
    rows = []
    new_jobs = 0
    skipped = 0
    with run_lock(output):
        try:
            service.authorize("query")
            jobs = []
            rng = random.Random(campaign["seed"])
            for repeat in range(campaign["repeats"]):
                block = [(r, m, repeat) for r in records for m in campaign["modes"]]
                rng.shuffle(block)
                jobs.extend(block)
            for question, mode, repeat in jobs:
                ident = fingerprint([question["id"], mode, repeat])[:24]
                path = output / "tasks" / (ident + ".json")
                if path.exists():
                    rows.append(json.loads(path.read_text("utf-8")))
                    skipped += 1
                    continue
                if (output / "STOP").exists() or max_jobs and new_jobs >= max_jobs:
                    break
                row = {
                    "task_id": ident,
                    "question_id": question["id"],
                    "question": question["question"],
                    "question_type": question["question_type"],
                    "mode": mode,
                    "repeat": repeat,
                    "started_at": now(),
                    "status": "running_unknown",
                    "index_id": s.index_id,
                    "llm_model": s.llm_model,
                    "embedding_model": s.embed_model,
                    "prompt_version": campaign["prompt_version"],
                    "run_type": campaign["run_type"],
                }
                write(path, row)
                start = time.perf_counter()
                operation_id.set("stage5-" + ident)
                try:
                    answer = await service.query(question["question"], mode)
                    retrieved = list(
                        dict.fromkeys(
                            f"{c['document_id']}:{p}"
                            for c in answer["citations"]
                            for p in range(c["page_start"], c["page_end"] + 1)
                        )
                    )
                    relevant = (
                        [f"{e['document_id']}:{e['page']}" for e in question.get("gold_evidence", [])]
                        if campaign["run_type"] == "formal"
                        else []
                    )
                    row.update(
                        answer=answer["answer"],
                        retrieval=answer["data"],
                        citations=answer["citations"],
                        metadata=answer["metadata"],
                        retrieved_pages=retrieved,
                        **retrieval_metrics(retrieved, relevant, s.chunk_top_k),
                    )
                    row.update(service.provider.usage(answer["operation_id"]))
                    row.update(
                        status="success",
                        human_accuracy=None,
                        faithfulness=None,
                        citation_accuracy=None,
                        unsupported_answer=None,
                    )
                except Exception as exc:
                    row.update(
                        status="error",
                        error=type(exc).__name__,
                        message=str(exc),
                        **service.provider.usage(operation_id.get()),
                    )
                row.update(completed_at=now(), elapsed_s=time.perf_counter() - start)
                row["raw_response_files"] = [
                    str(p.relative_to(output))
                    for p in (output / "requests").glob("*.json")
                    if json.loads(p.read_text("utf-8")).get("operation_id") == operation_id.get()
                ]
                write(path, row)
                rows.append(row)
                new_jobs += 1
                if row["status"] == "error":
                    break
        finally:
            await service.close()
            rows = [json.loads(path.read_text("utf-8")) for path in sorted((output / "tasks").glob("*.json"))]
            write(
                output / "summary.json",
                {
                    "modes": summarize(rows),
                    "answerable_modes": summarize(
                        [r for r in rows if r.get("question_type") != "unanswerable"]
                    ),
                    "refusal_modes": summarize([r for r in rows if r.get("question_type") == "unanswerable"]),
                    "new_jobs_this_process": new_jobs,
                    "reused_tasks": skipped,
                    "running_unknown": sum(r["status"] == "running_unknown" for r in rows),
                    "rows": len(rows),
                    "run_type": campaign["run_type"],
                },
            )
            (output / "raw.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8"
            )
            if campaign["run_type"] in ("formal", "diagnostic") and any(
                r["status"] == "success" for r in rows
            ):
                from research.stage5_charts import render

                observed = [
                    {**r, "estimated_usd": r.get("estimated_cost_by_currency", {}).get("USD")}
                    for r in rows
                    if r["status"] == "success"
                ]
                render(
                    observed,
                    output / "figures",
                    campaign["run_type"].upper() + " / " + campaign["index_id"] + "; human scores separate",
                    output / "raw.jsonl",
                )
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--index-id", default="88cd4d771166d7de")
    p.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--seed", type=int, default=20261031)
    p.add_argument("--kind", choices=["formal", "diagnostic"], default="formal")
    p.add_argument("--allow-model-calls", action="store_true")
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    records = (
        load_dataset(args.dataset)
        if args.kind == "formal"
        else [json.loads(x) for x in args.dataset.read_text("utf-8-sig").splitlines() if x.strip()]
    )
    if args.kind == "formal":
        check_formal(records)
    base = expansion_settings()
    store = Store(base.data_dir)
    if base.index_id != args.index_id:
        p.error("索引版本不匹配；不能默默使用其他语料")
    validate_evidence(records, store)
    validate_scope(
        records if args.kind == "formal" else [r for r in records if r["question_type"] != "unanswerable"],
        store,
        base,
    )
    s = settings_for(base, len(records) * len(args.modes) * args.repeats, args.allow_model_calls)
    campaign = make_campaign(s, records, args.modes, args.repeats, args.seed, args.kind)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output / "campaign_proposal.json", campaign)
    if not args.allow_model_calls:
        print(
            json.dumps(
                {
                    "status": "proposal_only",
                    "approved_questions": len(records) if args.kind == "formal" else 0,
                    "campaign": campaign,
                },
                ensure_ascii=False,
            )
        )
        return
    asyncio.run(execute(s, store, records, campaign, args.output))


if __name__ == "__main__":
    main()
