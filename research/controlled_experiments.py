"""V2 same-corpus, common-generator comparisons. CLI defaults to a zero-request proposal."""

import argparse
import asyncio
import json
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx
import tiktoken

from backend.config import Settings, ROOT
from backend.expansion import expansion_settings
from backend.parsing import digest
from backend.quality import fingerprint
from backend.rag import MODES, GROUNDING, RAGService
from backend.models import Provider, ModelUnavailable, operation_id
from backend.llm import DeepSeekClient, LLMError
from backend.embedding import EmbeddingError
from backend.pilot import graph_embedding
from backend.store import Store, now
from backend.text_baseline import TextBaseline, TEXT_METHODS, pack_chunks
from backend.research_schema import PROTOCOL
from research.stage6_experiments import load_frozen
from research.stage5_experiments import RecordingTransport, run_lock, settings_for
from research.run_experiments import validate_scope, validate_evidence
from research.evidence_metrics import evidence_metrics
from research.corpus_snapshot import create_snapshot, load_snapshot, matching_snapshot, runtime_index

METHODS = (*MODES, *TEXT_METHODS)
GENERATOR = "course-common-generator-v2"
SYSTEM = GROUNDING + "\n按给出的原文证据与辅助关系解释问题。引用必须来自原文证据的SOURCE头。"
PROMPT_TEMPLATE = "问题：{question}\n\n原文证据：\n{context}\n\n辅助实体关系：\n{graph}"
LLM_ONLY_SYSTEM = "用中文解释NLP问题；没有课程材料，不要伪造课程引用。"
ENTITY_TOKENS = RELATION_TOKENS = 1500
SEED = 20261104


class RetrievalError(ValueError):
    pass


def pack_context(citations, data, budget, limit):
    """Pack complete graph records and source chunks, counting the delivered separators."""
    encoder = tiktoken.get_encoding("cl100k_base")

    def count(text):
        return len(encoder.encode(text, disallowed_special=()))

    graph = {"entities": [], "relationships": []}
    omitted = 0
    for kind in graph:
        for row in data.get(kind, []):
            graph[kind].append(row)
            if count(json.dumps(graph, ensure_ascii=False)) > min(3000, budget // 2):
                graph[kind].pop()
                omitted += 1
    graph_text = json.dumps(graph, ensure_ascii=False) if any(graph.values()) else ""
    chunks, audit = pack_chunks(citations, max(0, budget - count(graph_text) - 4), limit)
    context = "\n\n".join(c["text"] for c in chunks)
    while chunks and count(context + "\n\n" + graph_text) > budget:
        audit["skipped_chunk_ids"].append(chunks.pop()["chunk_id"])
        context = "\n\n".join(c["text"] for c in chunks)
    audit.update(
        context_tokens=count(context + "\n\n" + graph_text),
        budget=budget,
        graph_tokens=count(graph_text),
        omitted_graph_records=omitted,
    )
    return chunks, context, graph_text, audit


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf-8")
    tmp.replace(path)


def planned_settings(s, count, methods, repeats=1):
    tasks = count * len(methods) * repeats
    s = settings_for(s, tasks, False)
    expected_llm = tasks + count * sum(m in MODES and m != "naive" for m in methods) * repeats
    expected_bge = count * sum(m in MODES or m in {"bge", "hybrid_text"} for m in methods) * repeats * 3
    s.max_calls = expected_llm * 2
    s.llm_input_cap = max(32768, expected_llm * 10000 * 2)
    s.llm_output_cap = max(4096, expected_llm * 4096 * 2)
    rates = (s.llm_input_price, s.llm_output_price, s.llm_cache_price)
    s.llm_usd_cap = (
        round((s.llm_input_cap * rates[0] + s.llm_output_cap * rates[1]) / 1e6, 6)
        if all(rate is not None for rate in rates)
        else None
    )
    s.embed_max_calls = s.kg_embedding_max_calls = max(2, expected_bge * 2)
    s.kg_embedding_token_cap = max(8192, expected_bge * 1200 * 2)
    s.embed_concurrency = 1
    return s, tasks, expected_llm, expected_bge


def text_admission(records):
    return [
        r["id"]
        for r in records
        if (r.get("research") or {}).get("index_support") != "sufficient"
        or (r.get("research") or {}).get("text_sufficiency") != "sufficient"
    ]


def plan(base, store, dataset_version, methods=METHODS, repeats=1, *, read_only=False):
    if (
        not methods
        or len(set(methods)) != len(methods)
        or any(m not in (*METHODS, "llm_only") for m in methods)
        or repeats < 1
    ):
        raise ValueError("方法必须唯一有效，重复次数为正")
    frozen, records = load_frozen(base.root, dataset_version)
    if "llm_only" in methods and len(methods) != 1:
        raise ValueError("LLM-only诊断必须单独计划，避免与课程证据评价混合")
    if frozen.get("evaluation_protocol") != PROTOCOL:
        raise ValueError("请按新协议审核并冻结题集")
    if frozen["kind"] == "answerable" and len(records) < 15:
        raise ValueError("至少15道人工获批可答题才可进行试点比较")
    if any(not r.get("research", {}).get("classification_confirmed") for r in records):
        raise ValueError("题集缺人工研究标签确认")
    if frozen["kind"] == "answerable" and text_admission(records):
        raise ValueError("主要文本RAG对比需分别确认OCR及实际索引充分；待核验或不足题留在OCR/图示诊断集合")
    s = expansion_settings(base)
    if frozen["index_id"] != s.index_id:
        raise ValueError("知识库身份不一致")
    validate_evidence(records, store)
    source_documents = validate_scope(records, store, s)
    from backend.review6 import indexed_text_identity

    indexed_text = indexed_text_identity(store, s.index_id)
    if "indexed_text" in frozen and indexed_text != frozen["indexed_text"]:
        raise ValueError("索引文本已改变，不能沿用冻结数据的实验计划")
    text = TextBaseline.build(s, store, allow_build=not read_only)
    snapshot_folder, snapshot = (matching_snapshot(s, text) if read_only else create_snapshot(s, store, text))
    s, tasks, expected_llm, expected_bge_max = planned_settings(s, len(records), methods, repeats)
    if s.llm_usd_cap is None:
        raise ValueError("缺少定价配置；先核价再生成费用上限")
    index = s.data_dir / "indexes" / s.index_id / s.index_id
    current_graph = digest(index / "graph_chunk_entity_relation.graphml")
    if current_graph != frozen["graph_sha256"]:
        raise ValueError("冻结后图谱已改变")
    code = {
        name: digest(ROOT / name)
        for name in [
            "research/controlled_experiments.py",
            "research/evidence_metrics.py",
            "research/paired_analysis.py",
            "research/corpus_snapshot.py",
            "backend/text_baseline.py",
            "backend/research_schema.py",
            "backend/rag.py",
            "backend/llm.py",
            "backend/embedding.py",
        ]
    }
    campaign = {
        "protocol": PROTOCOL,
        "run_type": "diagnostic" if methods == ("llm_only",) or methods == ["llm_only"] else "formal",
        "phase": "rectification",
        "dataset_version": dataset_version,
        "dataset_kind": frozen["kind"],
        "dataset_sha256": fingerprint(records),
        "dataset_file_sha256": frozen["dataset_sha256"],
        "index_id": s.index_id,
        "corpus_snapshot": {"id": snapshot["id"], "manifest_sha256": digest(snapshot_folder / "manifest.json")},
        "corpus": {
            "pages": sorted(s.kg_scope["pages"], key=lambda page: (page["document_id"], page["page"])),
            "documents": source_documents,
            "scope_sha256": text.manifest["spec"]["scope_sha256"],
            "ocr_parser": s.index_spec["parser"],
            "ocr_revision": None,
        },
        "graph_sha256": current_graph,
        "indexed_text": indexed_text,
        "methods": list(methods),
        "repeats": repeats,
        "questions": len(records),
        "planned_tasks": tasks,
        "seed": SEED,
        "generator": GENERATOR,
        "prompt_sha256": fingerprint(SYSTEM),
        "prompt_template_sha256": fingerprint(PROMPT_TEMPLATE),
        "temperature": 0,
        "max_output_tokens": s.llm_max_output,
        "cache": {"lightrag_llm": False, "provider_cache_hits": "recorded"},
        "dataset_splits": {
            split: sum((row.get("research") or {}).get("split", "unassigned") == split for row in records)
            for split in sorted({(row.get("research") or {}).get("split", "unassigned") for row in records})
        },
        "context_tokens": s.context_tokens,
        "chunk_top_k": s.chunk_top_k,
        "top_k": s.top_k,
        "text_baseline": text.manifest,
        "llm_spec": s.llm_spec,
        "embedding_spec": s.embedding_spec,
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
        "expected_llm_requests_without_retries": expected_llm,
        "embedding_request_upper_estimate_without_retries": expected_bge_max,
        "concurrency": 1,
        "max_retries": 1,
        "code": code,
        "comparison": "retrieval-mechanism control with common generator; official retrieval preserved, final synthesis unified",
        "pricing": "configured historical rates for planning; fresh official verification and new explicit approval required before paid execution",
        "llm_only": "separate pretraining-knowledge diagnostic, no course faithfulness/citation score"
        if "llm_only" in methods
        else "not_selected",
    }
    try:
        campaign["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except subprocess.CalledProcessError:
        campaign["git_commit"] = "uncommitted"
    campaign["experiment_id"] = "course40-" + fingerprint(campaign)[:20]
    campaign["plan_hash"] = fingerprint(campaign)[:20]
    s.llm_budget_id = "rectification-" + campaign["plan_hash"] + "-llm"
    s.embed_budget_id = s.kg_embedding_budget_id = "rectification-" + campaign["plan_hash"] + "-bge"
    s.llm_authorization = s.data_dir / "rectification_authorization.json"
    campaign.update(llm_budget_id=s.llm_budget_id, embedding_budget_id=s.embed_budget_id)
    return s, campaign, records


class ControlledService(RAGService):
    def __init__(self, s, store, campaign, output):
        transport = RecordingTransport(output / "requests", (s.llm_key, s.embed_key))
        embedding = graph_embedding(s)
        embedding.transport = transport
        super().__init__(
            s,
            store,
            Provider(s, llm_client=DeepSeekClient(s, transport=transport), embedding_client=embedding),
        )
        self.testing = False
        self.campaign = campaign
        snapshot_folder = s.data_dir / "research_snapshots" / campaign["corpus_snapshot"]["id"]
        snapshot = load_snapshot(snapshot_folder)
        if digest(snapshot_folder / "manifest.json") != campaign["corpus_snapshot"]["manifest_sha256"]:
            raise ValueError("实验清单绑定的研究快照已改变")
        self.s.research_working_dir = runtime_index(snapshot_folder, output)
        self.frozen_sources = {row["chunk_id"]: row for row in json.loads((snapshot_folder / "sources.json").read_text("utf-8"))}
        self.text = TextBaseline(snapshot_folder / "text")
        if self.text.manifest != campaign["text_baseline"]:
            raise ValueError("执行加载的文本索引与实验清单不一致")
        graph_path = self.s.research_working_dir / s.index_id / "graph_chunk_entity_relation.graphml"
        self.loaded_index = {
            "graph_sha256": digest(graph_path),
            "text_index_id": self.text.manifest["id"],
            "corpus_sha256": self.text.manifest["spec"]["corpus_sha256"],
            "scope_sha256": self.text.manifest["spec"]["scope_sha256"],
            "snapshot_id": snapshot["id"],
        }
        if self.loaded_index["graph_sha256"] != campaign["graph_sha256"]:
            raise ValueError("执行加载的图谱与实验清单不一致")

    def sources(self, data):
        if self.testing:
            return super().sources(data)
        citations = []
        for chunk in data.get("chunks", []):
            row = self.frozen_sources.get(chunk.get("chunk_id"))
            if row:
                citations.append({**row, "reference_id": chunk.get("reference_id")})
        return citations

    def authorize(self, action):
        grant = (
            json.loads(self.s.llm_authorization.read_text("utf-8"))
            if self.s.llm_authorization.exists()
            else {}
        )
        if grant.get("approved") is not True or any(grant.get(k) != v for k, v in self.campaign.items()):
            raise ModelUnavailable("整改实验尚无与题集、方法、代码和独立预算匹配的新授权")

    async def query(self, question, method):
        self.authorize("query")
        op = "controlled-" + fingerprint([question, method, time.time_ns()])[:20]
        operation_id.set(op)
        started = time.perf_counter()
        raw = {}
        if method in MODES:
            from lightrag import QueryParam

            rag = await self.get()
            raw = await rag.aquery_data(
                question,
                QueryParam(
                    mode=method,
                    top_k=self.s.top_k,
                    chunk_top_k=self.s.chunk_top_k,
                    max_total_tokens=self.s.context_tokens,
                    max_entity_tokens=ENTITY_TOKENS,
                    max_relation_tokens=RELATION_TOKENS,
                    enable_rerank=False,
                ),
            )
            if (
                raw.get("status") == "failure"
                and raw.get("metadata", {}).get("failure_reason") != "no_results"
            ):
                raise RetrievalError(raw.get("message", "官方检索失败"))
            data = raw.get("data", {})
            citations = self.sources(data)
            for c in citations:
                c["text"] = next(
                    (
                        r.get("content", c["text"])
                        for r in data.get("chunks", [])
                        if r.get("chunk_id") == c["chunk_id"]
                    ),
                    c["text"],
                )
        elif method == "llm_only":
            citations = []
        else:
            vector = None if method == "bm25" else (await self.provider.embedding.embed([question]))[0]
            citations = self.text.retrieve(question, method, vector)
        graph = raw.get("data", {}) if method in MODES and method != "naive" else {}
        citations, context, graph_text, packing = pack_context(
            citations, graph, self.s.context_tokens, self.s.chunk_top_k
        )
        prompt = PROMPT_TEMPLATE.format(question=question, context=context, graph=graph_text)
        system = SYSTEM
        if method == "llm_only":
            prompt, system = question, LLM_ONLY_SYSTEM
        answer = await self.provider.llm_client.llm(prompt, system)
        if method != "llm_only":
            try:
                self.validate_citations(answer, citations)
            except ValueError as exc:
                raise LLMError(str(exc)) from exc
        return {
            "answer": answer,
            "citations": citations,
            "retrieval": raw,
            "packing": packing,
            "generation_input_sha256": fingerprint([prompt, system]),
            "loaded_index": self.loaded_index,
            "operation_id": op,
            "elapsed_s": time.perf_counter() - started,
        }


def failure_status(exc):
    if any(word in str(exc).lower() for word in ["timeout", "timed out", "超时"]):
        return "timeout"
    if isinstance(exc, (asyncio.TimeoutError, httpx.TimeoutException)):
        return "timeout"
    if isinstance(exc, ModelUnavailable) and any(w in str(exc).lower() for w in ["预算", "budget", "额度"]):
        return "budget_stopped"
    if isinstance(exc, LLMError):
        return "model_error"
    return "retrieval_error" if isinstance(exc, (EmbeddingError, ValueError)) else "model_error"


def task_summary(rows):
    result = {}
    for method in sorted({r["mode"] for r in rows}):
        group = [r for r in rows if r["mode"] == method]
        counts = {
            state: sum(r["status"] == state for r in group)
            for state in [
                "pending",
                "not_run",
                "success",
                "model_error",
                "retrieval_error",
                "timeout",
                "budget_stopped",
                "cancelled",
                "unknown",
            ]
        }
        result[method] = {
            "planned": len(group),
            "states": counts,
            "completion_rate": counts["success"] / len(group),
            "scorable": sum(r["status"] == "success" and bool(r.get("answer")) for r in group),
            "score_missing": sum(
                r["status"] == "success" and bool(r.get("answer")) and r.get("rubric_score") is None
                for r in group
            ),
            "planned_score_missing": sum(r.get("rubric_score") is None for r in group),
            "terminal_tasks": sum(
                r["status"] in {"success", "model_error", "retrieval_error", "timeout", "cancelled"}
                for r in group
            ),
            "unknown_tasks": counts["unknown"],
            "quality_valid_n": sum(
                r["status"] == "success" and r.get("rubric_score") is not None for r in group
            ),
            "api_request_failures": sum(r.get("api_request_failures", 0) for r in group),
        }
    return result


async def execute(s, store, records, campaign, output, *, service_factory=ControlledService, max_jobs=None):
    output.mkdir(parents=True, exist_ok=True)
    service = service_factory(s, store, campaign, output)
    try:
        service.authorize("query")
        with run_lock(output):
            manifest = output / "manifest.json"
            if manifest.exists() and json.loads(manifest.read_text("utf-8")) != campaign:
                raise ValueError("实验配置改变，不能沿用结果目录")
            write(manifest, campaign)
            jobs = [
                (q, m, r) for q in records for m in campaign["methods"] for r in range(campaign["repeats"])
            ]
            random.Random(campaign["seed"]).shuffle(jobs)
            for q, m, r in jobs:
                ident = fingerprint([q["id"], m, r])[:24]
                file = output / "tasks" / (ident + ".json")
                if not file.exists():
                    write(
                        file,
                        {
                            "task_id": ident,
                            "question_id": q["id"],
                            "question": q["question"],
                            "question_type": q["question_type"],
                            "mode": m,
                            "repeat": r,
                            "status": "pending",
                            "index_id": s.index_id,
                            "request_may_have_started": False,
                            "run_type": "formal",
                            "rubric_score": None,
                        },
                    )
            attempted = 0
            for q, m, r in jobs:
                ident = fingerprint([q["id"], m, r])[:24]
                file = output / "tasks" / (ident + ".json")
                row = json.loads(file.read_text("utf-8"))
                if row["status"] != "pending" and not (
                    row["status"] == "cancelled" and not row["request_may_have_started"]
                ):
                    continue
                if (output / "STOP").exists() or max_jobs and attempted >= max_jobs:
                    break
                row.update(status="unknown", request_may_have_started=True, started_at=now())
                write(file, row)
                start = time.perf_counter()
                event_start = len(getattr(service.provider, "events", []))
                operation_id.set(None)
                try:
                    result = await service.query(q["question"], m)
                    row.update(result, status="success")
                    row.update(service.provider.usage(result["operation_id"]))
                    if m != "llm_only":
                        row.update(evidence_metrics(result["citations"], q, s.chunk_top_k))
                except asyncio.CancelledError:
                    row.update(status="cancelled", message="cancelled during request; not auto-retried")
                    write(file, row)
                    raise
                except Exception as exc:
                    row.update(status=failure_status(exc), error=type(exc).__name__, message=str(exc))
                    row.update(service.provider.usage(operation_id.get()))
                row.update(elapsed_s=time.perf_counter() - start, completed_at=now())
                events = getattr(service.provider, "events", [])[event_start:]
                row["api_request_failures"] = sum(
                    bool(e.get("error")) or (e.get("http_status") or 0) >= 400 for e in events
                )
                row["raw_response_files"] = [
                    str(p.relative_to(output))
                    for p in (output / "requests").glob("*.json")
                    if json.loads(p.read_text("utf-8")).get("operation_id")
                    == row.get("operation_id", operation_id.get())
                ]
                write(file, row)
                attempted += 1
                if row["status"] == "budget_stopped":
                    for pending in (output / "tasks").glob("*.json"):
                        task = json.loads(pending.read_text("utf-8"))
                        if task["status"] == "pending":
                            task.update(
                                status="budget_stopped",
                                message="stopped before request; budget exhausted",
                                request_may_have_started=False,
                            )
                            write(pending, task)
                    break
            return [json.loads(p.read_text("utf-8")) for p in sorted((output / "tasks").glob("*.json"))]
    finally:
        await service.close()
        rows = [json.loads(p.read_text("utf-8")) for p in sorted((output / "tasks").glob("*.json"))]
        if rows:
            write(
                output / "summary.json",
                {"methods": task_summary(rows), "quality_scores": None, "protocol": PROTOCOL},
            )
            (output / "raw.jsonl").write_text(
                "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--methods", nargs="+", choices=(*METHODS, "llm_only"), default=list(METHODS))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--allow-model-calls", action="store_true")
    args = parser.parse_args()
    base = Settings()
    store = Store(base.data_dir)
    s, campaign, records = plan(base, store, args.version, args.methods, args.repeats)
    output = base.root / "research/rectification/runs" / campaign["plan_hash"]
    write(
        base.root / "research/rectification/plans" / campaign["plan_hash"] / "proposal.json",
        {"status": "pending_new_budget_approval", "campaign": campaign, "calls_started": False},
    )
    print(json.dumps(campaign, ensure_ascii=False))
    if args.allow_model_calls:
        s.enabled = s.embed_enabled = s.kg_embedding_enabled = True
        asyncio.run(execute(s, store, records, campaign, output))


if __name__ == "__main__":
    main()
