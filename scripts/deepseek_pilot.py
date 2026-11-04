"""Bounded official-core pilot. Default command is local planning, never inference."""

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT, Settings
from backend.context import operation_id
from backend.llm import DeepSeekClient
from backend.pilot import authorize, make_plan
from backend.rag import MODES, RAGService
from backend.semantic import atomic_json
from backend.store import Store, now


def extraction_prompts(text):
    from lightrag.prompt import PROMPTS, resolve_entity_extraction_prompt_profile

    profile = resolve_entity_extraction_prompt_profile({"language": "Chinese"}, False)
    common = {
        "tuple_delimiter": PROMPTS["DEFAULT_TUPLE_DELIMITER"],
        "completion_delimiter": PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
        "entity_types_guidance": profile["entity_types_guidance"],
        "language": "Chinese",
    }
    context = {
        **common,
        "examples": "\n".join(profile["entity_extraction_examples"]).format(**common),
        "max_total_records": 32,
        "max_entity_records": 16,
    }
    return (
        PROMPTS["entity_extraction_system_prompt"].format(**context),
        PROMPTS["entity_extraction_user_prompt"].format(**context, input_text=text, heading_context_block=""),
    )


async def diagnostics(s, store, out, resume=False):
    client = DeepSeekClient(s)
    model_list = await client.models()
    atomic_json(out / "models.json", model_list)
    if not model_list["available"]:
        raise ValueError("当前账户未列出 deepseek-flash，未替换模型，也未发起生成请求")
    plan = make_plan(s, store)
    doc = next(c for c in plan["chunks"] if c["page_start"] == 43)
    from backend.semantic import SemanticService

    chunks = SemanticService(s, store, testing=True).prepare(s.kg_scope)
    text = next(c["text"] for c in chunks if c["__id__"] == doc["__id__"])
    partial_path = out / "diagnostics.partial.json"
    if partial_path.exists() and not resume:
        raise ValueError("已有部分诊断，需核对后显式 --resume，不自动重复请求")
    records = json.loads(partial_path.read_text("utf-8")).get("records", []) if partial_path.exists() else []
    tests = [
        ("basic", "用一句话概括这段课程原文：\n" + text, None),
        ("chinese_nlp", "只根据以下课程原文解释 BERT 的结构和预训练任务，保留英文术语：\n" + text, None),
    ]
    for name, prompt, system in tests:
        if any(record["name"] == name for record in records):
            continue
        operation_id.set("deepseek-diagnostic-" + name)
        answer = await client.llm(prompt, system_prompt=system)
        records.append({"name": name, "answer": answer, "event": client.events[-1]})
        atomic_json(out / "diagnostics.partial.json", {"source": doc, "records": records})
    system, prompt = extraction_prompts(text)
    operation_id.set("deepseek-diagnostic-extraction")
    raw = await client.llm(prompt, system_prompt=system)
    from lightrag.operate import _process_extraction_result

    nodes, edges = await _process_extraction_result(
        raw, doc["__id__"], int(time.time()), file_path=doc["name"]
    )
    extraction = {
        "name": "official_tuple_extraction",
        "raw_output": raw,
        "entities": dict(nodes),
        "relationships": [{"endpoints": list(k), "records": v} for k, v in edges.items()],
        "completion_marker": raw.rstrip().endswith("<|COMPLETE|>"),
        "event": client.events[-1],
    }
    result = {
        "source": doc,
        "records": records,
        "extraction": extraction,
        "model_list_verified": True,
        "status": "passed" if nodes and edges and extraction["completion_marker"] else "failed",
    }
    atomic_json(out / "diagnostics.json", result)
    if result["status"] != "passed":
        raise ValueError("真实抽取未满足完成标记及实体/关系解析检查，已保存原始结果")
    return result


async def build(s, store, out, resume=False):
    service = RAGService(s, store)
    started = time.perf_counter()
    try:
        documents = list(dict.fromkeys(p["document_id"] for p in s.kg_scope["pages"]))
        for doc in documents:
            if service.state(doc)["status"] in {"failed", "interrupted", "indexing"} and not resume:
                raise ValueError("有未完成图谱操作；先检查日志，再显式 --resume")
            await service.index(doc)
        quality = await service.quality()
        if not quality["entities"] or not quality["relationships"]:
            store.execute(
                "UPDATE index_documents SET status='failed',error='empty_graph' WHERE index_id=?",
                (s.index_id,),
            )
            raise ValueError("真实图谱为空，不能标记构建成功")
        before = {
            k: quality[k]
            for k in ("chunks", "entities", "relationships", "traceable_entities", "traceable_relationships")
        }
        await service.close()
        service.instance = None
        after = await service.quality()
        reloaded = before == {k: after[k] for k in before}
        if not reloaded:
            raise ValueError("图谱重载检查不一致")
        result = {
            "status": "passed",
            "index_id": s.index_id,
            "plan_hash": make_plan(s, store)["plan_hash"],
            "elapsed_s": time.perf_counter() - started,
            "quality": quality,
            "reload_verified": reloaded,
            "completed_at": now(),
            "source_rows": store.rows("SELECT * FROM chunk_sources WHERE index_id=?", (s.index_id,)),
        }
        atomic_json(out / "build.json", result)
        return result
    finally:
        await service.close()


def mechanism_check(mode, data):
    chunks = bool(data.get("chunks"))
    entities, relationships = bool(data.get("entities")), bool(data.get("relationships"))
    if mode == "naive":
        return chunks and not entities and not relationships
    if mode == "local":
        return chunks and entities
    if mode == "global":
        return chunks and relationships
    return chunks and entities and relationships


async def validate(s, store, out, resume=False):
    path = out / "retrieval.json"
    previous = json.loads(path.read_text("utf-8")) if path.exists() else {}
    if previous.get("status") == "passed":
        return previous
    if previous and not resume:
        raise ValueError("已有部分模式结果，需检查后显式 --resume；不会自动重跑成功问题")
    results = previous.get("results", [])
    successful = {(r["mode"], r["question"]) for r in results if r["status"] == "passed"}
    service = RAGService(s, store)
    try:
        for item in s.kg_scope["questions"]:
            for mode in MODES:
                if (mode, item["question"]) in successful:
                    continue
                started = time.perf_counter()
                result = await service.query(item["question"], mode, stream=False)
                data = result["data"]
                hit_pages = [c["page_start"] for c in result["citations"]]
                row = {
                    "question": item["question"],
                    "mode": mode,
                    "index_id": result["index_id"],
                    "answer": result["answer"],
                    "citations": result["citations"],
                    "retrieved_data": data,
                    "metadata": result["metadata"],
                    "elapsed_s": time.perf_counter() - started,
                    "usage": service.provider.usage(result["operation_id"]),
                    "mechanism_verified": mechanism_check(mode, data),
                    "expected_page_hit": bool(set(item["evidence_pages"]) & set(hit_pages)),
                    "answer_quality_review": "pending_human_review",
                }
                row["status"] = (
                    "passed"
                    if row["mechanism_verified"] and result["answer"].strip() and result["citations"]
                    else "failed"
                )
                results.append(row)
                atomic_json(
                    path,
                    {"status": "partial", "results": results, "plan_hash": make_plan(s, store)["plan_hash"]},
                )
                if row["status"] != "passed":
                    raise ValueError("模式返回证据不足或不符合对应机制，已保存真实结果并停止")
        final = {
            "status": "passed",
            "results": results,
            "plan_hash": make_plan(s, store)["plan_hash"],
            "note": "Five course questions x five official modes. Mechanical evidence checks, not a scored benchmark.",
        }
        atomic_json(path, final)
        return final
    finally:
        await service.close()


async def main(args):
    s, store = Settings(), Store(Settings().data_dir)
    plan = make_plan(s, store)
    root = ROOT / "research/deepseek"
    root.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "plan.json", plan)
    if args.command == "plan":
        print(
            json.dumps(
                {
                    "plan_hash": plan["plan_hash"],
                    "calls_made": 0,
                    "missing": s.llm_missing,
                    "page_count": len(s.kg_scope["pages"]),
                    "chunks": plan["chunk_count"],
                    "llm_caps": plan["llm_caps"],
                    "embedding_caps": plan["embedding_caps"],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    if args.command == "models":
        models = await DeepSeekClient(s).models()
        atomic_json(root / "models.json", models)
        print(
            json.dumps(
                {"available": models["available"], "model_ids": [m["id"] for m in models["data"]]},
                ensure_ascii=False,
            )
        )
        return
    if not args.allow_model_calls:
        raise ValueError("真实诊断、构图与检索均需 --allow-model-calls 和匹配计划的授权文件")
    action = {"diagnostics": "diagnostics", "build": "build", "validate": "query", "all": "diagnostics"}[
        args.command
    ]
    authorize(s, store, action)
    if not s.kg_embedding_enabled or s.kg_embedding_budget_id == s.embed_budget_id:
        raise ValueError("本阶段 BGE-M3 必须另行启用并使用独立预算 ID；不能复用上阶段剩余额度")
    out = root / "runs" / plan["plan_hash"]
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(out / "plan.json", plan)
    try:
        stages = ["diagnostics", "build", "validate"] if args.command == "all" else [args.command]
        for stage in stages:
            saved = (
                out
                / {"diagnostics": "diagnostics.json", "build": "build.json", "validate": "retrieval.json"}[
                    stage
                ]
            )
            if saved.exists() and json.loads(saved.read_text("utf-8")).get("status") == "passed":
                print(stage, "reused", flush=True)
                continue
            authorize(s, store, {"diagnostics": "diagnostics", "build": "build", "validate": "query"}[stage])
            if stage == "diagnostics":
                await diagnostics(s, store, out, args.resume)
            elif stage == "build":
                await build(s, store, out, args.resume)
            else:
                await validate(s, store, out, args.resume)
            print(stage, "completed", flush=True)
        atomic_json(
            out / "run.json",
            {"status": "completed_requested_stages", "stages": stages, "completed_at": now()},
        )
    except BaseException as exc:
        atomic_json(out / "last_error.json", {"type": type(exc).__name__, "message": str(exc), "at": now()})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        nargs="?",
        choices=["plan", "models", "diagnostics", "build", "validate", "all"],
        default="plan",
    )
    parser.add_argument("--allow-model-calls", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        asyncio.run(main(args))
    except Exception as error:
        print(type(error).__name__ + ": " + str(error), file=sys.stderr)
        sys.exit(1)
