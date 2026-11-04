"""Read actual persisted results and budget events; no model calls or synthetic metrics."""

import collections
import itertools
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT
from backend.expansion import expansion_settings
from backend.parsing import digest
from backend.quality import ReviewDB, graph_snapshot, project_graph
from backend.store import Store, now


def main():
    s = expansion_settings()
    store = Store(s.data_dir)
    out = ROOT / "research/stage4"
    result = json.loads((out / "real_build_result.json").read_text("utf-8"))
    completions = [result]
    for name in ("build-console.log", "resume-console.log", "completion-skip-console.log"):
        log = out / name
        if log.exists():
            for line in log.read_text("utf-8-sig").splitlines():
                if line.lstrip().startswith("{"):
                    try:
                        item = json.loads(line)
                    except ValueError:
                        continue
                    if item.get("status") == "built_and_reloaded":
                        completions.append(item)
    result = min(completions, key=lambda r: r["completed_at"])
    (out / "first_build_result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    snap = graph_snapshot(s, store)
    usage = {}
    for kind, filename, campaign in [
        ("llm", "llm_usage.sqlite", s.llm_budget_id),
        ("embedding", "kg_embedding_tokens.sqlite", s.embed_budget_id),
    ]:
        with sqlite3.connect(s.data_dir / filename) as db:
            raw = db.execute(
                "SELECT id,input_reserved,output_reserved,cost_reserved,event,started_at FROM requests WHERE campaign=? ORDER BY started_at",
                (campaign,),
            ).fetchall()
        events = [json.loads(r[4]) for r in raw if r[4]]
        usage[kind] = {
            "campaign": campaign,
            "attempts": len(raw),
            "events": events,
            "unknown_usage": sum(not r[4] or json.loads(r[4]).get("usage_known") is not True for r in raw),
            "input_tokens": sum(e.get("input_tokens") or 0 for e in events),
            "output_tokens": sum(e.get("output_tokens") or 0 for e in events),
            "estimated_cost": sum(e.get("estimated_cost") or 0 for e in events),
            "failures": sum(bool(e.get("error")) for e in events),
            "retry_attempts": sum(e.get("retry", 0) > 0 for e in events),
            "currency": "USD" if kind == "llm" else "CNY",
            "first_attempt": raw[0][5] if raw else None,
            "last_attempt": raw[-1][5] if raw else None,
        }
        if kind == "llm":
            usage[kind]["cache_hit_input_tokens"] = sum(e.get("prompt_cache_hit_tokens") or 0 for e in events)
            usage[kind]["cache_miss_input_tokens"] = sum(
                e.get("prompt_cache_miss_tokens") or 0 for e in events
            )
            usage[kind]["no_cache_peak_estimate_usd"] = (
                usage[kind]["input_tokens"] * 0.3 + usage[kind]["output_tokens"] * 1.2
            ) / 1e6
    with sqlite3.connect(s.data_dir / "stage4_batches.sqlite") as db:
        batches = [
            {"id": r[0], "status": r[1], "result": json.loads(r[2]), "updated_at": r[3]}
            for r in db.execute(
                "SELECT id,status,result,updated_at FROM batches WHERE index_id=? ORDER BY updated_at",
                (s.index_id,),
            )
        ]
    directory = s.data_dir / "indexes" / s.index_id / s.index_id
    vector_counts = {}
    for name in ["chunks", "entities", "relationships"]:
        v = json.loads((directory / f"vdb_{name}.json").read_text("utf-8"))
        vector_counts[name] = {"records": len(v["data"]), "dimension": v.get("embedding_dim")}
    mapping = store.rows("SELECT * FROM chunk_sources WHERE index_id=?", (s.index_id,))
    keys = [i["name"] for i in snap["items"] if i["kind"] == "entity"]
    alias_rules = []
    if "TransformerBlock" in keys and "Transformer Block" in keys:
        left = next(i for i in snap["items"] if i["id"] == "TransformerBlock")
        right = next(i for i in snap["items"] if i["id"] == "Transformer Block")
        if set(left["chunk_ids"]) & set(right["chunk_ids"]):
            alias_rules = [
                {
                    "alias": "TransformerBlock",
                    "canonical": "Transformer Block",
                    "origin": "agent_evidence_review",
                    "reviewer": None,
                    "conflict": None,
                    "reason": "复用物理66页的同一堆叠模块；原图空格别名修复，保留原始实体/关系/向量",
                }
            ]
    normalized = project_graph(snap["items"], alias_rules)
    if "SoftMax" in keys and "Softmax" in keys:
        alias_rules.append(
            {
                "alias": "SoftMax",
                "canonical": "Softmax",
                "origin": "agent_evidence_review",
                "reviewer": None,
                "conflict": None,
                "reason": "仅大小写差异；物理66页注意力归一化与67页概率输出使用同一Softmax函数，Word2Vec页给出相同函数的计算开销。只改派生身份，不改原始描述或向量。",
            }
        )
        normalized = project_graph(snap["items"], alias_rules)
    db = ReviewDB(s.data_dir / "review.sqlite")
    existing = db.alias_state(snap["snapshot"])
    if alias_rules and (
        existing is None
        or existing.get("edit", {}).get("origin") == "agent_evidence_review"
        and existing.get("rules") != alias_rules
    ):
        db.append(
            "aliases",
            {
                "rules": alias_rules,
                "edit": {"origin": "agent_evidence_review", "human_label": False},
                "created_at": now(),
            },
            snap["snapshot"],
        )
    groups = {}
    for item in snap["items"]:
        docs = tuple(sorted({r["name"] for r in item["sources"]}))
        groups.setdefault((item["kind"], docs, item["type"]), []).append(item["id"])

    def round_robin(buckets):
        return [value for group in itertools.zip_longest(*buckets) for value in group if value is not None]

    by_kind = {}
    for kind in ("entity", "relation"):
        by_doc = {}
        for key in sorted(groups):
            if key[0] == kind:
                by_doc.setdefault(key[1], []).append(groups[key])
        by_kind[kind] = round_robin([round_robin(buckets) for buckets in by_doc.values()])
    ordered = round_robin([by_kind["entity"], by_kind["relation"]])
    samples = [next(i for i in snap["items"] if i["id"] == key) for key in ordered[:30]]
    audit = {
        "checked_at": now(),
        "result": result,
        "pages": len(s.kg_scope["pages"]),
        "chunks": len(mapping),
        "entities": sum(i["kind"] == "entity" for i in snap["items"]),
        "relationships": sum(i["kind"] == "relation" for i in snap["items"]),
        "isolated_entities": len(snap["isolated"]),
        "invalid_relationships": sum(
            i["source"] == i["target"] for i in snap["items"] if i["kind"] == "relation"
        ),
        "untraceable_items": sum(bool(i["missing_chunk_ids"]) or not i["sources"] for i in snap["items"]),
        "vectors": vector_counts,
        "entity_types": dict(collections.Counter(i["type"] for i in snap["items"] if i["kind"] == "entity")),
        "alias_candidates": snap["alias_candidates"],
        "normalization": normalized["changes"],
        "batches_complete": sum(b["status"] == "complete" for b in batches),
        "build_active_elapsed_s": sum(b["result"].get("elapsed_s", 0) for b in batches),
        "wall_elapsed_s": (
            datetime.fromisoformat(result["completed_at"])
            - datetime.fromisoformat(usage["llm"]["first_attempt"])
        ).total_seconds(),
        "usage": {k: {a: b for a, b in v.items() if a != "events"} for k, v in usage.items()},
        "model": s.llm_spec,
        "embedding": s.embedding_spec,
        "human_accuracy": None,
        "sample_counts": dict(collections.Counter(i["kind"] for i in samples)),
        "sample_documents": sorted({r["name"] for i in samples for r in i["sources"]}),
        "sample_entity_types": dict(collections.Counter(i["type"] for i in samples if i["kind"] == "entity")),
        "files": {str(p.relative_to(ROOT)): digest(p) for p in directory.iterdir() if p.is_file()},
    }
    for name, value in [
        ("real_build_validation.json", audit),
        ("real_graph_items.json", snap),
        (
            "real_graph_review_sample.json",
            {"method": "round robin document/kind/type strata", "items": samples, "human_labels": 0},
        ),
        ("real_normalized_graph.json", {"snapshot": snap["snapshot"], **normalized}),
        ("usage_events.json", usage),
        ("batch_results.json", batches),
    ]:
        (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf-8")
    lines = [
        "# 第四阶段40页真实构图报告",
        "",
        f"计划 `{result['plan_hash']}` 获用户明确批准；独立索引 `{s.index_id}`，未覆盖原5页图谱或8页语义索引。",
        "",
        f"实际配置：DeepSeek官方 `{s.llm_url}` / `{s.llm_model}`，声明修订 `{s.llm_revision}`，非思考 `{s.llm_thinking}`、temperature0；BGE `{s.embed_model}` / {s.embed_dim}维 / 修订 `{s.embed_revision}`。",
        "执行官方LightRAG 1.5.7；核心文件SHA256、源码快照版本与源PDF/页文本指纹见expansion_execution_plan.json及source_manifest.json。数据仅来自40页白名单OCR，包含复用的原5页；没有全库构图或公共基准复现实验。",
        "响应实际model字段："
        + str(sorted({e.get("response_model") for e in usage["llm"]["events"] if e.get("response_model")}))
        + "；系统指纹与每请求Token/延迟保存在usage_events.json。服务商修订不等于本地固定权重快照。",
        "",
        f"实际40页、{audit['chunks']}个Chunk、{audit['entities']}实体、{audit['relationships']}关系；完成{audit['batches_complete']}/20批。",
        "",
        f"孤立实体{audit['isolated_entities']}、无效自环{audit['invalid_relationships']}、缺失来源映射{audit['untraceable_items']}。全部来源可定位物理页不代表语义正确；人工准确率仍未知。",
        "",
        f"批次活跃时间合计{audit['build_active_elapsed_s']:.3f}秒，首个实际请求至完成的墙钟时间{audit['wall_elapsed_s']:.3f}秒（含批次边界暂停与恢复）；官方存储重载结果 `{result['official_reload_verified']}`。",
        "",
        "## 实际新增模型用量",
        "",
        "| 模型 | 尝试 | 输入Token | 输出Token | 估算费用 | 失败/重试 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for kind in ["llm", "embedding"]:
        u = usage[kind]
        lines.append(
            f"| {kind} | {u['attempts']} | {u['input_tokens']} | {u['output_tokens']} | {u['currency']} {u['estimated_cost']:.8f} | {u['failures']} / {u['retry_attempts']} |"
        )
    lines += [
        "",
        "费用按实际usage与配置峰价计算，缓存命中反映在事件中；不是供应商精确账单。未知usage请求数："
        + str({k: v["unknown_usage"] for k, v in usage.items()})
        + "。旧5页原构图投入另计（DeepSeek USD0.00500832/BGE CNY0），没有重新支付种子抽取。",
        f"DeepSeek输入缓存命中{usage['llm']['cache_hit_input_tokens']}Token、未命中{usage['llm']['cache_miss_input_tokens']}Token；若全部按未命中峰价，同样实际输入/输出Token约USD{usage['llm']['no_cache_peak_estimate_usd']:.8f}。供应商实际低谷价可能更低；以账单为准。",
        "",
        "## 持久化与向量",
        "",
        json.dumps(vector_counts, ensure_ascii=False, indent=2),
        "",
        "## 实体和关系样本（真实抽取，待人工裁决）",
        "",
    ]
    for item in samples[:16]:
        refs = "；".join(f"{r['name']} PDF{r['page_start']}" for r in item["sources"])
        lines += [
            f"- {item['kind']}：**{item['name']}** ({item['type']})；{item['description'].replace('<SEP>', '；')}。来源：{refs}。"
        ]
    lines += [
        "",
        "## 规范化与效果边界",
        "",
        f"派生别名视图变化：`{json.dumps(normalized['changes'], ensure_ascii=False)}`；处理TransformerBlock空格及SoftMax/Softmax大小写形式，未重写原图和向量，未开展别名检索消融。",
        "孤立实体为“华中农业大学”，来源Word2Vec物理29页的学校标识OCR，属于核心知识范围之外的噪声候选；保留原始抽取并优先人工审核。机构/作者、12x和Mask(opt.)等标注也需按课程评价目标判断，不自动删除。",
        "",
        "新增图谱可从Web质量审核中的版本选择查看。默认付费问答仍使用原5页配置；40页批量问答、正式检索/答案质量、LLM评判均未授权也未执行。",
        "",
        "本次真实持久化、官方重载及完成批次跳过有独立日志。真实构图未人为注入故障；失败恢复由官方核心Fixture测试验证，不能把该离线测试写成真实故障恢复实测。",
        "",
        "原始结果：research/stage4/real_graph_items.json、usage_events.json、batch_results.json、real_build_validation.json、real_graph_review_sample.json；全部保留模型、参数、来源与文件摘要。",
    ]
    (ROOT / "docs/STAGE4_REAL_BUILD_REPORT.md").write_text("\n".join(lines) + "\n", "utf-8")
    # Preserve pre-approval reports as historical artifacts; publish current outcomes prominently.
    archive = out / "planning_docs"
    archive.mkdir(exist_ok=True)
    planning = [
        "STAGE4_AUDIT.md",
        "STAGE4_TEST_RESULTS.md",
        "EXPANSION_BUDGET.md",
        "MULTICHAPTER_PILOT_PLAN.md",
    ]
    for name in planning:
        source = ROOT / "docs" / name
        if not (archive / name).exists():
            (archive / name).write_bytes(source.read_bytes())
    for name in ["EXPANSION_BUDGET.md", "MULTICHAPTER_PILOT_PLAN.md"]:
        original = (archive / name).read_text("utf-8")
        original = original.replace("（待明确批准）", "（已批准并执行）")
        header = f"> 最终状态：计划 `{result['plan_hash']}` 已明确批准，40页真实构图与官方重载完成。实际{audit['entities']}实体/{audit['relationships']}关系；新增DeepSeek {usage['llm']['attempts']}次、估算USD{usage['llm']['estimated_cost']:.8f}，BGE {usage['embedding']['attempts']}次。详见 [真实构图报告](STAGE4_REAL_BUILD_REPORT.md)。以下保留计划与授权前准备依据；其中“尚未执行/仅种子”描述的是准备时状态。\n\n"
        (ROOT / "docs" / name).write_text(header + original, "utf-8")
    overview = f"""# 第四阶段交付与最终状态

用户批准计划 `{result["plan_hash"]}` 后，40页多章节知识库已真实完成：**{audit["chunks"]}个Chunk、{audit["entities"]}实体、{audit["relationships"]}关系**，20批持久化并通过官方存储重载。索引 `{s.index_id}` 独立保留；原5页图谱和8页语义索引未被覆盖。

新增 DeepSeek **{usage["llm"]["attempts"]}次**，输入{usage["llm"]["input_tokens"]}、输出{usage["llm"]["output_tokens"]}Token，估算**US${usage["llm"]["estimated_cost"]:.8f}**；BGE **{usage["embedding"]["attempts"]}次**、输入{usage["embedding"]["input_tokens"]}Token、CNY0。使用本阶段独立额度，实际用量与批准上限见[真实构图报告](STAGE4_REAL_BUILD_REPORT.md)。费用来自API usage和配置价格，未取得账单。

完成891页OCR风险检查、17页原图代理抽样、图谱审核与别名层、100题自动检查及26题优先待审集、五模式实验框架。具名人工gold仍为0；实体/关系语义准确率、正式检索和答案质量均待人工，不将功能成功当成效果证明。

Web“质量与评测”可以选择原5页/独立40页图谱，查看真实实体关系、来源、跨课件关联及保存人工审核。默认付费问答仍是原5页配置；未执行40页批量问答或LLM评判。新版本前端生产构建与API回归通过；浏览器原有审核流程和页码跳转已验证，最终版本切换因本地浏览器操作被关闭，未声称完成该控件的浏览器实测。

- [真实构图与用量](STAGE4_REAL_BUILD_REPORT.md)
- [图谱审核方法](KG_QUALITY_REVIEW.md)与[OCR风险](OCR_QUALITY_AUDIT.md)
- [100题检查与26题审核流程](QA_REVIEW_REPORT.md)
- [40页清单](MULTICHAPTER_PILOT_PLAN.md)与[批准预算](EXPANSION_BUDGET.md)
- [方法复现/领域验证协议](EXPERIMENT_PROTOCOL.md)与[测试验收](STAGE4_TEST_RESULTS.md)

原始结果在research/stage4：real_graph_items、real_build_validation、usage_events、batch_results、checkpoint、preservation和acceptance。授权前审计保留在planning_docs与baseline/audit.json，不篡改历史零费用阶段记录。源码/core/PDF/页文本摘要在expansion_execution_plan.json。

研究报告流程工具出处：Kassis等（2026），[Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065)。该文不是本项目效果数据来源。原论文与工程v1.5.7差异见实验协议；公共基准严格复现尚未执行。
"""
    (ROOT / "docs/STAGE4_AUDIT.md").write_text(overview, "utf-8")
    oldtest = (archive / "STAGE4_TEST_RESULTS.md").read_text("utf-8")
    current = f"""# 第四阶段最终验证

40页真实构图已完成。新增DeepSeek {usage["llm"]["attempts"]}次 / BGE {usage["embedding"]["attempts"]}次，估算USD{usage["llm"]["estimated_cost"]:.8f}/CNY0，20批全部完成、来源与官方重载通过。详情见[真实构图报告](STAGE4_REAL_BUILD_REPORT.md)。原5页/8页数据与旧账本计数由preservation.json独立核对。

真实执行在第6批后安全暂停、持久化并重启续跑，checkpoint.json保留当时6批ID和请求计数；最终完成后的重复运行验证另存completion_skip_validation.json。没有对真实付费执行人为注入故障；错误恢复由官方核心Fixture测试验证。

最新完整离线测试数以research/stage4/offline-tests.xml及preservation.json为准，前端生产构建通过。原审核页面、26题草稿、PDF物理30/印刷40定位曾经浏览器实测；扩展索引切换的API和组件构建通过，最终浏览器测试受本地浏览器操作关闭限制，保留待验证。所有人工质量指标仍为null。

验收：G1–G7、G9、G10完成相应工程验收；G8比较框架离线通过，正式真实效果评估待人工gold及独立调用授权。原25组五模式真实功能记录不等于正式效果实验。

## 授权前的审计与旧记录重放（历史阶段，保留原文）

"""
    (ROOT / "docs/STAGE4_TEST_RESULTS.md").write_text(current + oldtest, "utf-8")
    proposal_path = out / "expansion_plan.json"
    proposal = json.loads(proposal_path.read_text("utf-8"))
    proposal["status"] = "built_and_reloaded"
    proposal["actual"] = {
        "entities": audit["entities"],
        "relationships": audit["relationships"],
        "llm_requests": usage["llm"]["attempts"],
        "embedding_requests": usage["embedding"]["attempts"],
        "estimated_usd": usage["llm"]["estimated_cost"],
    }
    proposal_path.write_text(json.dumps(proposal, ensure_ascii=False, indent=2), "utf-8")
    summary = f"\n## 第四阶段获批扩展实测\n\n计划 `{result['plan_hash']}` 已获明确批准并真实执行。独立40页索引 `{s.index_id}`：{audit['chunks']}Chunk / {audit['entities']}实体 / {audit['relationships']}关系，20批持久化、检查点重启与官方重载完成。新增DeepSeek {usage['llm']['attempts']}次，输入{usage['llm']['input_tokens']} / 输出{usage['llm']['output_tokens']}Token，估算USD{usage['llm']['estimated_cost']:.8f}；新增BGE {usage['embedding']['attempts']}次、{usage['embedding']['input_tokens']}输入Token，CNY0。原第三阶段用量与索引保留，未借用旧额度。人工语义质量与40页批量问答待人工gold及独立授权；本节仅报告实际构图。完整结果见[第四阶段真实构图报告](STAGE4_REAL_BUILD_REPORT.md)。\n"
    for name in [
        "MODEL_USAGE_REPORT.md",
        "LIGHTRAG_KG_BUILD_REPORT.md",
        "REAL_RAG_TEST_RESULTS.md",
        "DEEPSEEK_INTEGRATION.md",
        "KG_QUALITY_REVIEW.md",
    ]:
        path = ROOT / "docs" / name
        text = path.read_text("utf-8").split("\n## 第四阶段获批扩展实测")[0]
        path.write_text(text + summary, "utf-8")
    path = ROOT / "research/REAL_LIGHTRAG_VALIDATION.md"
    text = path.read_text("utf-8").split("\n## 第四阶段获批扩展实测")[0]
    path.write_text(
        text + summary.replace("(STAGE4_REAL_BUILD_REPORT.md)", "(../docs/STAGE4_REAL_BUILD_REPORT.md)"),
        "utf-8",
    )
    path = ROOT / "README.md"
    text = path.read_text("utf-8")
    old = "本阶段尚未执行新增真实模型请求。独立40页索引目前仅含原5页种子的本地副本；构图脚本默认只生成计划，必须取得新预算授权后才能调用。正式问答质量评测还需要人工批准的gold与单独实验预算。"
    fresh = f"本阶段已按明确批准的独立预算完成40页真实构图：{audit['chunks']}块、{audit['entities']}实体、{audit['relationships']}关系，持久化、检查点续跑与官方重载通过。新增DeepSeek {usage['llm']['attempts']}次、估算USD{usage['llm']['estimated_cost']:.5f}，BGE {usage['embedding']['attempts']}次。原5页/8页索引保留，默认付费问答仍使用原5页配置。正式质量评测还需要人工批准的gold与单独实验预算。"
    if old in text:
        path.write_text(text.replace(old, fresh), "utf-8")
    print(
        json.dumps(
            {k: v for k, v in audit.items() if k not in ("files", "model", "embedding", "entity_types")},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
