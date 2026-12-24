"""Read-only study inventory and pre-freeze planning from persisted evidence."""

import json
import subprocess
from collections import Counter
from datetime import datetime, timezone

import networkx as nx
from fastapi import APIRouter, HTTPException

from .parsing import digest
from .quality import fingerprint
from .rag import MODES
from .review6 import ReviewService, content_of, indexed_text_identity
from .answer_review import AnswerReview, resource_summary
from .text_baseline import TextBaseline
from .live_pilot_status import inventory as live_pilot_inventory
from .evidence_selection_status import inventory as evidence_selection_inventory
from .hotpot_model_status import inventory as hotpot_model_inventory
from .graph_context_status import inventory as graph_context_inventory
from .autonomous_status import inventory as autonomous_inventory
from .chronology_status import inventory as chronology_inventory
from .reader_confirmation_status import inventory as reader_confirmation_inventory
from .large_study_status import inventory as large_study_inventory
from .completion_status import inventory as completion_inventory
from research.public_benchmark import read_status as public_status, paper_plan
from research.paper_workflow import readiness as paper_readiness


def read(path):
    return json.loads(path.read_text("utf-8")) if path.is_file() else {}


def resource(path, *, link=None):
    return {
        "version": digest(path) if path.is_file() else None,
        "updated_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
        if path.is_file()
        else None,
        "link": link,
    }


def research_router(settings, store, semantic, expanded, status_provider):
    router = APIRouter(prefix="/api/research")
    gold = ReviewService(settings, store)
    grading = AnswerReview(settings)
    root = settings.root

    def artifact(name):
        return root / "research" / name

    def diagnostic_file():
        return next(iter(sorted(artifact("deepseek/runs").glob("*/retrieval.json"))), artifact("missing"))

    def diagnostics():
        return read(diagnostic_file()).get("results", [])

    def graph_info(profile):
        index = profile.index_id
        path = settings.data_dir / "indexes" / index / index / "graph_chunk_entity_relation.graphml"
        graph = nx.read_graphml(path) if path.is_file() else None
        return {
            **resource(path, link="#graph"),
            "id": index,
            "pages": len((profile.kg_scope or {}).get("pages", [])),
            "available": graph is not None,
            "nodes": graph.number_of_nodes() if graph is not None else None,
            "edges": graph.number_of_edges() if graph is not None else None,
        }

    def snapshot_info(profile):
        from research.corpus_snapshot import matching_snapshot

        try:
            baseline = TextBaseline.build(profile, store, allow_build=False)
            folder, snapshot = matching_snapshot(profile, baseline)
            return {**resource(folder / "manifest.json"), "state": "verified", "id": snapshot["id"],
                    "pages": len(snapshot["scope"]), "chunks": snapshot["chunks"]}
        except (OSError, ValueError, KeyError):
            return {"state": "not_prepared", "id": None, "pages": 0, "chunks": 0}

    @router.get("")
    def summary():
        state = gold.listing()
        rows = state["items"]
        source = store.rows(
            "SELECT id, sha256, page_count, updated_at FROM documents WHERE removed=0 ORDER BY id"
        )
        candidates = artifact("datasets/candidates.jsonl")
        semantic_status = semantic.status()
        active = semantic_status["index"]
        if active["state"] == "ready":
            target = semantic.active()
            active = {**active, **resource(target / "manifest.json", link="#chat")}
        else:
            active = None
        build_file = artifact("stage4/real_build_validation.json")
        build = read(build_file)
        formal = [r for r in grading.runs() if "kind" in r]
        with grading.connect() as db:
            scored_runs = dict(
                db.execute(
                    "SELECT source_run, COUNT(*) FROM sessions WHERE kind='formal' "
                    "AND revealed_at IS NOT NULL GROUP BY source_run"
                )
            )
        formal_files = {p.parent.name: p for p in grading.run_paths()}
        for run in formal:
            run.update(resource(formal_files[run["id"]], link="/api/research/formal/" + run["id"]))
            run["revealed_sessions"] = scored_runs.get(run["id"], 0)
        source_pages = store.search_scope()["page_count"]
        historic = diagnostics()
        approved = [r for r in rows if r["review_status"] == "approved"]
        runtime = status_provider()
        models = {}
        for kind, configured, spec in [
            ("llm", not settings.llm_missing, settings.llm_spec),
            ("embedding", not settings.embedding_missing, settings.embedding_spec),
        ]:
            connection = read(settings.data_dir / f"{kind}_connection.json")
            models[kind] = {
                "model": spec["model"],
                "configured": configured,
                "historical_connected_at": connection.get("checked_at")
                if connection.get("status") == "connected"
                else None,
                "historical_model": connection.get("response_model"),
                "same_spec": connection.get("spec") == spec,
                "calls_enabled": runtime[kind]["calls_enabled"],
            }
        return {
            "course": {
                "documents": len(source),
                "pages": sum(d["page_count"] for d in source),
                "version": fingerprint([(d["id"], d["sha256"]) for d in source]),
                "updated_at": max((d["updated_at"] for d in source if d["updated_at"]), default=None),
                "link": "#library",
            },
            "candidate_pool": {
                **resource(candidates, link="/api/research/candidates"),
                "count": sum(bool(line.strip()) for line in candidates.read_text("utf-8-sig").splitlines())
                if candidates.is_file()
                else 0,
            },
            "review": {
                **resource(gold.directory / "materials.json", link="#review"),
                **state["progress"],
                "scope_pages": len(state["scope_pages"]),
                "reserve": sum(not r["recommended"] and r["category"] != "unanswerable" for r in rows),
                "refusal": sum(r["category"] == "unanswerable" for r in rows),
                "splits": dict(Counter((r.get("research") or {}).get("split", "unassigned") for r in rows)),
                "content_types": dict(
                    Counter((r.get("research") or {}).get("content_type", "unassigned") for r in rows)
                ),
                "evidence_types": dict(
                    Counter(t for r in rows for t in (r.get("research") or {}).get("evidence_types", []))
                ),
                "legacy_categories": dict(Counter(r["category"] for r in rows)),
                "approved_content_types": len(
                    {
                        (r.get("research") or {}).get("content_type", r["category"])
                        for r in approved
                        if r["category"] != "unanswerable"
                    }
                ),
                "updated_at": max(
                    [r["last_saved_at"] for r in rows if r["last_saved_at"]] or [state.get("created_at")]
                ),
                "current_version": fingerprint(
                    [(r["id"], r["revision"], r["material_version"], r["review_status"]) for r in rows]
                ),
                "frozen": [
                    {k: r[k] for k in ("version_hash", "kind", "count", "created_at")}
                    for r in gold.versions()
                ],
            },
            "semantic": active,
            "source_search_pages": source_pages,
            "graphs": [graph_info(settings)] + ([graph_info(expanded)] if expanded else []),
            "models": models,
            "runtime": runtime,
            "research_snapshot": snapshot_info(expanded or settings),
            "public_benchmark": public_status(root),
            "history": {
                **resource(diagnostic_file(), link="/api/research/diagnostics"),
                "count": len(historic),
                "questions": len({r["question"] for r in historic}),
                "passed": sum(
                    r.get("status") == "passed" and bool(r.get("mechanism_verified")) for r in historic
                ),
                "index_id": historic[0].get("index_id") if historic else None,
                "scope_pages": len((settings.kg_scope or {}).get("pages", []))
                if historic and historic[0].get("index_id") == settings.index_id
                else None,
                "accuracy": None,
            },
            "formal": formal,
            "autonomous": {
                "policy": "autonomous_review",
                "course": read(artifact("local_study/course_review_status.json")),
                "datasets": read(artifact("local_study/dataset_status.json")),
            },
            "build": {
                **resource(build_file, link="/api/research/build"),
                "index_id": read(artifact("stage4/real_build_result.json")).get("index_id"),
                "pages": build.get("pages"),
                "chunks": build.get("chunks"),
            },
        }

    @router.get("/public-benchmark")
    def public_benchmark():
        return {"resources": public_status(root), "plan": paper_plan(root),
                "diagnostic": read(artifact("public_benchmark/lexical_diagnostic.json")),
                "workflow": paper_readiness(root), "lexical_study": read(artifact("lexical_study/status.json"))}

    @router.get("/live-pilot")
    def live_pilot(question_id: str | None = None):
        try:
            return live_pilot_inventory(root, question_id=question_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/evidence-selection")
    def evidence_selection(question_id: str | None = None):
        try:
            return evidence_selection_inventory(root, question_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/hotpot-model")
    def hotpot_model(question_id: str | None = None):
        try:
            return hotpot_model_inventory(root, question_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/graph-context")
    def graph_context(question_id: str | None = None):
        try:
            return graph_context_inventory(root, question_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/autonomous")
    def autonomous(question_id: str | None = None):
        try:
            return autonomous_inventory(root, question_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/chronology")
    def chronology(question_id: str | None = None):
        try:
            return chronology_inventory(root, question_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/reader-confirmation")
    def reader_confirmation(question_id: str | None = None):
        try:
            return reader_confirmation_inventory(root, question_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/large-local")
    def large_local(question_id: str | None = None):
        try:
            return large_study_inventory(root, question_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get("/completion")
    def completion_progress():
        try:
            return completion_inventory(root)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @router.get('/course-reader')
    def course_reader(cohort: str = 'development', question: str | None = None):
        from .course_reader_status import reader_snapshot
        if cohort not in ('development', 'extension'):
            raise HTTPException(400, '请选择开发对照或课程扩展回归。')
        try:
            return reader_snapshot(root, cohort, question)
        except (ValueError, KeyError) as error:
            raise HTTPException(409, str(error)) from error

    @router.get("/diagnostics")
    def diagnostic_results():
        fields = (
            "question",
            "mode",
            "index_id",
            "answer",
            "citations",
            "elapsed_s",
            "usage",
            "mechanism_verified",
            "expected_page_hit",
            "answer_quality_review",
            "status",
        )
        return {
            "kind": "historical_functional_diagnostic",
            "accuracy": None,
            "results": [{k: r.get(k) for k in fields} for r in diagnostics()],
        }

    @router.get("/formal/{run_id}")
    def formal_run(run_id: str):
        from research.controlled_experiments import task_summary

        path = next((p for p in grading.run_paths() if p.parent.name == run_id), None)
        if path is None:
            raise HTTPException(404, "正式运行不存在")
        try:
            manifest, _, rows, _, _, _ = grading.run_data(path.parent)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise HTTPException(409, "正式运行来源校验失败") from exc
        return {
            **resource(path, link="#grading"),
            "dataset_version": manifest["dataset_version"],
            "kind": manifest["dataset_kind"],
            "index_id": manifest["index_id"],
            "run_id": run_id,
            "planned_methods": manifest.get("methods", manifest.get("modes", [])),
            "methods": task_summary(rows),
            "resources": resource_summary(rows),
            "quality": None,
            "quality_note": "人工质量结果按评分会话记录，请在答案盲审页查看已揭示评分。",
        }

    @router.get("/candidates")
    def candidates():
        path = artifact("datasets/candidates.jsonl")
        return (
            [json.loads(line) for line in path.read_text("utf-8-sig").splitlines() if line.strip()]
            if path.is_file()
            else []
        )

    @router.get("/build")
    def build_result():
        # Expose measured fields, not local paths or raw provider responses.
        result = read(artifact("stage4/real_build_validation.json"))
        execution = read(artifact("stage4/expansion_execution_plan.json"))
        batches = execution.get("batches", [])
        return {
            **{
                k: result.get(k)
                for k in (
                    "checked_at",
                    "pages",
                    "chunks",
                    "entities",
                    "relationships",
                    "usage",
                    "human_accuracy",
                )
            },
            "seed_index": execution.get("seed_index_id"),
            "index_id": execution.get("index_id"),
            "batches": len(batches),
            "added_chunks": sum(len(b.get("chunk_ids", [])) for b in batches) if batches else None,
        }

    @router.get("/plan")
    def preview():
        from research.controlled_experiments import (
            ENTITY_TOKENS,
            RELATION_TOKENS,
            GENERATOR,
            METHODS,
            PROMPT_TEMPLATE,
            SEED,
            SYSTEM,
            planned_settings,
            text_admission,
        )

        material = gold.listing()
        versions = gold.versions()
        answerable = [r for r in material["items"] if r["category"] != "unanswerable"]
        refusal = [r for r in material["items"] if r["category"] == "unanswerable"]
        target = [r for r in answerable if r["recommended"]]
        allowed = [r for r in answerable if r["review_status"] == "approved" and not text_admission([r])]
        frozen = max(
            (r for r in versions if r["kind"] == "answerable"), key=lambda r: r["created_at"], default=None
        )
        planned_records = target
        blockers = []
        if not frozen:
            blockers.append("缺少人工冻结的可答题集")
        else:
            from research.stage6_experiments import load_frozen

            try:
                _, planned_records = load_frozen(root, frozen["version_hash"])
                if text_admission(planned_records):
                    blockers.append("该冻结版本含索引或 OCR 证据待核验／不足的题，需另冻文本主评测子集")
            except (OSError, ValueError, KeyError):
                blockers.append("冻结快照无法校验")
        if len(allowed) < 15:
            blockers.append(f"文本主评测至少需要 15 道获批且 OCR 与实际索引充分的题，当前 {len(allowed)} 道")
        if len({(r.get("research") or {}).get("content_type") for r in allowed} - {None}) < 3:
            blockers.append("文本主评测至少覆盖 3 种人工确认的内容类型")
        blockers.append("此预览无执行授权。冻结后须生成并批准匹配的独立预算。")
        s, tasks, llm, bge = planned_settings(
            expanded or settings, frozen["count"] if frozen else len(target), METHODS
        )
        graph = graph_info(s)
        indexed_text = indexed_text_identity(store, s.index_id)
        text_baseline = None
        snapshot_status = {"state": "not_prepared", "id": None}
        if graph["available"]:
            try:
                baseline = TextBaseline.build(s, store, allow_build=False)
                text_baseline = {**resource(baseline.folder / "manifest.json"), **baseline.manifest}
                from research.corpus_snapshot import matching_snapshot

                try:
                    folder, snapshot = matching_snapshot(s, baseline)
                    snapshot_status = {"state": "verified", "id": snapshot["id"], "manifest_sha256": digest(folder / "manifest.json"),
                                       "pages": len(snapshot["scope"]), "chunks": snapshot["chunks"]}
                except (OSError, ValueError, KeyError):
                    blockers.append("独立研究快照待创建或完整性校验失败")
            except (OSError, ValueError, KeyError) as exc:
                blockers.append(f"同语料文本基线校验失败：{exc.strerror if isinstance(exc, OSError) else exc}")
        if not graph["available"] or text_baseline is None:
            blockers.append("当前图谱或同语料文本基线索引尚未就绪")
        if s.llm_usd_cap is None:
            blockers.append("缺少可核验的费用上限")
        try:
            git = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=3, check=True
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            git = None
        build_files = [
            "research/controlled_experiments.py",
            "research/corpus_snapshot.py",
            "research/evidence_metrics.py",
            "backend/rag.py",
            "backend/research_schema.py",
            "backend/llm.py",
            "backend/embedding.py",
            "backend/text_baseline.py",
        ]
        code = {n: digest(root / n) for n in build_files if (root / n).is_file()}
        price = read(artifact("stage4/price_recheck.json"))
        prices_match = [s.llm_input_price, s.llm_output_price, s.llm_cache_price] == [
            price.get("input_peak_usd_per_million"),
            price.get("output_peak_usd_per_million"),
            price.get("cache_hit_peak_usd_per_million"),
        ]
        result = {
            "kind": "read_only_proposal",
            "experiment_id": None,
            "authorized": False,
            "blockers": blockers,
            "dataset": {
                "id": "course40-answerable" if frozen else "course40-recommended-preview",
                "version": frozen["version_hash"] if frozen else material.get("material_hash"),
                "content_sha256": frozen["dataset_sha256"]
                if frozen
                else fingerprint([(r["id"], content_of(r)) for r in target]),
                "frozen": bool(frozen),
                "planned_questions": frozen["count"] if frozen else len(target),
                "scope_pages": len(material["scope_pages"]),
                "answerable_pool": len(answerable),
                "refusal_pool": len(refusal),
                "refusal_versions": [v["version_hash"] for v in versions if v["kind"] == "refusal"],
                "splits": dict(
                    Counter((r.get("research") or {}).get("split", "unassigned") for r in planned_records)
                ),
                "eligible_answerable": len(allowed),
                "text_diagnostic_ids": text_admission(answerable),
                "development_exposure": "当前候选页曾参与开发，未知暴露不视为独立验证。",
            },
            "index": {
                **graph,
                "scope_pages": [{"document_id": p["document_id"], "page": p["page"]}
                                for p in (s.kg_scope or {}).get("pages", [])],
                "indexed_text": indexed_text,
                "text_baseline": text_baseline,
                "research_snapshot": snapshot_status,
                "ocr_parser": s.index_spec["parser"],
                "ocr_revision": None,
                "ocr_note": "历史索引使用原始 OCR；派生修订未写入此索引。",
            },
            "code": {"git_commit": git, "build_sha256": fingerprint(code) if code else None, "files": code},
            "models": {
                "llm": {k: v for k, v in s.llm_spec.items() if k != "url"},
                "embedding": {k: v for k, v in s.embedding_spec.items() if k != "url"},
            },
            "prompt": {
                "version": GENERATOR,
                "system": SYSTEM,
                "template": PROMPT_TEMPLATE,
                "system_hash": fingerprint(SYSTEM),
                "template_hash": fingerprint(PROMPT_TEMPLATE),
            },
            "retrieval": {
                "methods": list(METHODS),
                "official_modes": {
                    mode: {
                        "keywords": mode != "naive",
                        "top_k": s.top_k,
                        "chunk_top_k": s.chunk_top_k,
                        "entity_tokens": ENTITY_TOKENS,
                        "relation_tokens": RELATION_TOKENS,
                        "rerank": False,
                    }
                    for mode in MODES
                },
                "chunking": s.strategy,
                "chunk_size": s.chunk_tokens,
                "chunk_overlap": s.overlap,
                "context_tokens": s.context_tokens,
                "max_output_tokens": s.llm_max_output,
            },
            "execution": {
                "temperature": 0,
                "order_seed": SEED,
                "model_seed": None,
                "order": "按固定种子打乱题目×方法×重复",
                "repeats": 1,
                "concurrency": 1,
                "llm_timeout_s": s.llm_timeout,
                "embedding_timeout_s": s.embed_timeout,
                "llm_retries": s.llm_retries,
                "embedding_retries": s.embed_max_retries,
                "cache": "LightRAG 应用 LLM 缓存关闭，供应商缓存命中随账本记录",
                "determinism": "种子只固定任务顺序，服务端生成可能变化",
                "resume": "仅续跑未执行任务；未知或已开始的失败请求保留，避免重复扣费",
                "stop": "持久化请求、Token、费用任一硬上限触发即停止；STOP 文件在下一任务前暂停",
            },
            "budget": {
                "tasks": tasks,
                "expected_llm_requests": llm,
                "embedding_upper_estimate": bge,
                "llm_request_cap": s.max_calls,
                "llm_input_cap": s.llm_input_cap,
                "llm_output_cap": s.llm_output_cap,
                "llm_usd_cap": s.llm_usd_cap,
                "embedding_request_cap": s.embed_max_calls,
                "embedding_input_cap": s.kg_embedding_token_cap,
                "llm_usd_per_million": {
                    "input": s.llm_input_price,
                    "output": s.llm_output_price,
                    "cache_hit": s.llm_cache_price,
                },
                "embedding_price_configured": s.embed_price,
                "price_checked_at": price.get("checked_at")
                if prices_match and price.get("deepseek_model") == s.llm_model
                else None,
                "price_version": digest(artifact("stage4/price_recheck.json"))
                if price and prices_match and price.get("deepseek_model") == s.llm_model
                else None,
            },
        }
        result["preview_hash"] = fingerprint(result)
        result["proposal_id"] = "preview-" + result["preview_hash"][:20]
        return result

    return router
