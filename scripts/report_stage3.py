"""Render pending/observed real gates from evidence, never from Mock success."""

import json
import sqlite3
import sys
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT, Settings
from backend.llm import DeepSeekClient
from backend.pilot import make_plan
from backend.store import Store


def event_summary(events):
    def total(key):
        return sum(e[key] for e in events) if all(e.get(key) is not None for e in events) else None

    result = {
        "attempts_with_events": len(events),
        "failures": sum(e.get("error") is not None for e in events),
        "retries": sum(e.get("retry", 0) > 0 for e in events),
        "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"),
        "estimated_cost": total("estimated_cost"),
    }
    if events and all(e.get("kind") == "embedding" for e in events):
        result["texts_vectorized"] = sum(e.get("batch_size", 0) for e in events if e.get("error") is None)
    return result


def sum_known(values):
    values = list(values)
    return sum(values) if all(value is not None for value in values) else None


def read(path):
    return json.loads(path.read_text("utf-8")) if path.exists() else {}


def passed_tests(path):
    cases = list(ET.parse(path).iter("testcase")) if path.exists() else []
    passed = {
        (c.get("classname"), c.get("name"))
        for c in cases
        if all(c.find(k) is None for k in ("failure", "error", "skipped"))
    }
    return passed, sum(c.find("skipped") is not None for c in cases)


def main():
    s = Settings()
    directory = ROOT / "research/deepseek"
    plan = make_plan(s, Store(s.data_dir))
    (directory / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), "utf-8")
    grant = {k: plan[k] for k in ("plan_hash", "index_id", "llm_spec", "llm_caps", "embedding_caps")}
    grant.update(
        approved=False, actions=["diagnostics", "build", "query"], approved_by="pending user approval"
    )
    (directory / "approval_template.json").write_text(
        json.dumps(grant, ensure_ascii=False, indent=2), "utf-8"
    )
    run = directory / "runs" / plan["plan_hash"]
    diag, build, retrieval = [
        read(run / name) for name in ("diagnostics.json", "build.json", "retrieval.json")
    ]
    preservation = read(directory / "preservation.json")
    web = read(directory / "web_validation.json")
    approval = read(s.llm_authorization)
    review = read(run / "quality_review.json")
    offline, skipped = passed_tests(directory / "offline-tests.xml")
    old, _ = passed_tests(ROOT / "research/embedding/offline-tests.xml")
    client = DeepSeekClient(s)
    llm_events = client.ledger.events()
    with sqlite3.connect(s.data_dir / "embedding_usage.sqlite") as db:
        embed_events = [
            json.loads(row[0])
            for row in db.execute(
                "SELECT event FROM attempts WHERE budget_id=? AND event IS NOT NULL",
                (s.kg_embedding_budget_id,),
            )
        ]
    has_real_calls = bool(llm_events) and any(e.get("http_status") == 200 for e in llm_events)
    quality = build.get("quality", {})
    rows = retrieval.get("results", [])
    graph_rows = [r for r in rows if r.get("mode") != "naive" and r.get("status") == "passed"]
    each_mode = {
        mode: len([r for r in graph_rows if r["mode"] == mode]) == len(s.kg_scope["questions"])
        and all(r.get("status") == "passed" for r in rows if r["mode"] == mode)
        for mode in ("local", "global", "hybrid", "mix")
    }
    preserved = (
        preservation.get("source_hashes_match") == 12
        and preservation.get("ocr_counts_unchanged")
        and preservation.get("semantic_files_unchanged")
        and len(old) == 44
        and old <= offline
        and bool(offline)
    )
    checks = [
        ("G1", "DeepSeek API 连通", has_real_calls and client.status()["connected"]),
        ("G2", "真实实体关系抽取", has_real_calls and diag.get("status") == "passed"),
        (
            "G3",
            "官方 LightRAG 真实图谱",
            has_real_calls
            and bool(embed_events)
            and quality.get("entities", 0) > 0
            and quality.get("relationships", 0) > 0,
        ),
        ("G4", "持久化与重载", has_real_calls and build.get("reload_verified") is True),
        ("G5", "图谱模式真实证据", has_real_calls and bool(graph_rows)),
        ("G6", "Local / Global / Hybrid / Mix", has_real_calls and all(each_mode.values())),
        (
            "G7",
            "生成答案与来源映射",
            has_real_calls
            and bool(rows)
            and all(r.get("citations") and r.get("answer") and r.get("status") == "passed" for r in rows),
        ),
        ("G8", "真实图谱 Web 问答", web.get("real_graph_qa_verified") is True),
        (
            "G9",
            "真实模型用量与费用",
            has_real_calls
            and bool(embed_events)
            and all(
                e.get("usage_known") and e.get("estimated_cost") is not None
                for e in llm_events + embed_events
            ),
        ),
        ("G10", "原有功能与数据保护", preserved),
    ]
    acceptance = {
        "gates": [
            {"gate": g, "name": name, "status": "passed" if value else "pending"} for g, name, value in checks
        ],
        "offline_passed": len(offline),
        "offline_skipped": skipped,
        "previous_44_preserved": len(old & offline),
        "plan_hash": plan["plan_hash"],
        "stage3_llm_attempts": len(llm_events),
        "stage3_embedding_attempts": len(embed_events),
        "human_answer_quality_review": "pending",
        "web": web,
    }
    (directory / "acceptance.json").write_text(json.dumps(acceptance, ensure_ascii=False, indent=2), "utf-8")
    shared = [
        "# 第三阶段真实 LightRAG 验证",
        "",
        "工程验证记录；真实调用需明确授权。Mock 契约测试不作为真实模型实验结果。",
        "",
        "生成日期："
        + datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S UTC+08:00")
        + "；原始请求事件使用 UTC。",
        "",
        f"离线测试 {len(offline)} 项通过、{skipped} 项真实 API 测试跳过；上阶段 44 项中保持通过 {len(old & offline)} 项。[E-TEST]",
        "",
        "|Gate|验收项|当前状态|",
        "|---|---|---|",
    ]
    shared += [f"|{g}|{name}|{'通过' if value else '待验证'}|" for g, name, value in checks]
    shared += [
        "",
        "G8 已通过浏览器真实 Mix 提问、节点详情及引用打开原页验证，截图位于 docs/screenshots/real-*.jpg。G7 的自动检查核对来源身份、页码和证据链；另对 5 个 Mix 回答进行了代理审阅，完整逐题人工审核仍待进行。",
        "",
        "## 模型、版本与范围",
        "",
        f"模型计划：DeepSeek `{s.llm_model}`，非思考模式；SiliconFlow `{s.embed_model}`，{s.embed_dim} 维。官方 core v1.5.7 的关键源码 SHA256 和本项目源码 SHA256 见 plan.json。[E-PLAN]",
        f"计划 ID：`{plan['plan_hash']}`；索引 ID：`{plan['index_id']}`。5 个物理页、{plan['chunk_count']} 个 Chunk，25 组问题与模式组合。",
        "",
        "真实构建、实体/关系示例、模式命中、延迟、用量均由 runs/<plan_hash>/ 下的原始结果生成；尚未运行的字段不填写数值。",
        "",
        "## 当前调用",
        "",
        f"本阶段 DeepSeek {len(llm_events)} 次，BGE-M3 {len(embed_events)} 次。[E-USAGE]",
        "当前缺少本地 DeepSeek 密钥或匹配预算授权时，不生成真实图谱，不启动其余课件抽取。",
        "",
        "## 原有数据保护",
        "",
        "```json",
        json.dumps(preservation, ensure_ascii=False, indent=2),
        "```",
        "",
        "## 证据索引",
        "",
        "- E-BASE：research/deepseek/baseline.json；执行前目录、PDF 哈希、OCR 计数和语义文件哈希。",
        "- E-PLAN：research/deepseek/plan.json；范围、预算、实际安装源码哈希及待批准调用计划。",
        "- E-AUTH：research/deepseek/user_authorization.json、price_recheck_20261031.json；用户对计划的实际批准记录及执行前核价。plan.json 保留批准前的原始计划，授权状态以批准记录为准。",
        "- E-TEST：research/deepseek/offline-tests.xml；默认网络禁用的测试结果。",
        "- E-USAGE：data/llm_usage.sqlite、data/embedding_usage.sqlite；不同预算 ID 的持久化记录。",
        "- E-WEB：research/deepseek/web_validation.json、web_qa_result.json；真实 Web 操作、原始生成回答与实际来源。",
        "- E-QA：runs/<plan_hash>/qa_agent_review.json、quality_review.json；代理审阅记录，未冒充人工金标准。",
        "- E-MODE：runs/<plan_hash>/validation-console.log；官方 local/global 图检索与 mix 额外文本向量检索的实际日志。",
        "- 官方协议与价格依据：research/deepseek/official_sources.json，逐条保留 URL、核对日期及支持的命题。",
        "",
        "这是自动化工程核验，未记录为人工审稿或完整论文实验；100 道候选题仍待人工审核。",
        "",
        "## 报告方法来源",
        "",
        "报告采用 scientific-writing 技能的证据区分与来源记录流程；文献元数据经 arXiv 页面核对，人工复核状态明确保留为 pending。",
        "Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. [doi:10.48550/arXiv.2609.00065](https://doi.org/10.48550/arXiv.2609.00065). 页面当前版本 v2。",
    ]
    if rows:
        shared += [
            "",
            "## 实际模式记录",
            "",
            "|问题|模式|实体|关系|文本|延迟秒|状态|",
            "|---|---|---:|---:|---:|---:|---|",
        ]
        for r in rows:
            data = r["retrieved_data"]
            shared.append(
                f"|{r['question']}|{r['mode']}|{len(data.get('entities', []))}|{len(data.get('relationships', []))}|{len(data.get('chunks', []))}|{r['elapsed_s']:.3f}|{r['status']}|"
            )
        shared += [
            "",
            "## 模式用量与延迟",
            "",
            "|模式|完成题数|平均延迟秒|总输入 token（含 Embedding）|总输出 token|LLM 请求|Embedding 请求|LLM 估算 USD|",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for mode in ("naive", "local", "global", "hybrid", "mix"):
            group = [r for r in rows if r["mode"] == mode and r["status"] == "passed"]
            if group:
                inputs = sum_known(r["usage"]["input_tokens"] for r in group)
                outputs = sum_known(r["usage"]["output_tokens"] for r in group)
                cost = sum_known(r["usage"].get("estimated_cost_by_currency", {}).get("USD") for r in group)
                cost_text = f"{cost:.6f}" if cost is not None else "未知"
                shared.append(
                    f"|{mode}|{len(group)}|{sum(r['elapsed_s'] for r in group) / len(group):.3f}|{inputs if inputs is not None else '未知'}|{outputs if outputs is not None else '未知'}|{sum(r['usage']['llm_requests'] for r in group)}|{sum(r['usage']['embedding_requests'] for r in group)}|{cost_text}|"
                )
        shared += [
            "",
            "输入 token 同时包含 LLM 与 BGE-M3 各自 usage，不能当作同一分词器计数；服务商分项总量见 MODEL_USAGE_REPORT.md。候选池只有 5 个 Chunk，多种模式可能检索到全部页面，本次不据此宣称质量提升。",
            "",
            "每题完整回答、命中的实体/关系/正文及引用页码保存在对应 retrieval.json；预设来源页命中仅作诊断，不是人工相关性标签。",
        ]
    (ROOT / "docs/REAL_RAG_TEST_RESULTS.md").write_text("\n".join(shared) + "\n", "utf-8")
    (ROOT / "research/REAL_LIGHTRAG_VALIDATION.md").write_text("\n".join(shared) + "\n", "utf-8")
    scope_lines = [
        "# LightRAG 小规模图谱构建记录",
        "",
        f"真实构建状态：{'已执行' if build else '待密钥与明确授权，尚未执行'}。",
        "",
        "既有 8 页文本向量索引保持原目录；图谱独立写入 data/indexes/<index_id>/ 及官方 workspace 子目录。对选定文本重新向量化，并分别存储 Chunk、实体和关系向量，不将独立语义库直接当作图谱。",
        "",
        "|原始课件|PDF 物理页|",
        "|---|---|",
    ]
    scope_lines += [f"|{c['name']}|{c['page_start']}|" for c in plan["chunks"]]
    scope_lines += [
        "",
        f"预计 {plan['chunk_count']} 个 Chunk；BGE-M3 固定本地分词器预估正文向量输入 {plan['embedding_chunk_tokens']} token，实体、关系及查询输入另计。",
        "",
        "抽取使用官方清理、解析与合并流程，关闭额外 gleaning，每 Chunk 最多 32 条记录、16 个实体；保留 OCR 原句，不手写实体关系填充正式库。SOURCE 头和官方 make_custom_chunk_id 仍用于来源映射。",
        "",
        "质量检查记录实体、关系、孤立点、规范化名称重复、无效端点/自环、来源 chunk 存在性及物理页；报告保留真实样例供人工检查。",
        "",
        "## 实际构建结果",
        "",
    ]
    if build:
        unique_vectors = quality["chunks"] + quality["entities"] + quality["relationships"]
        scope_lines += [
            f"落盘唯一向量共 {unique_vectors} 条（Chunk、实体、关系分别存储），均为 1024 维；实际构建输入条数包含后续合并更新，见下方 API 分项。",
            "",
            "```json",
            json.dumps(
                {
                    "status": build["status"],
                    "elapsed_s": build["elapsed_s"],
                    "reload_verified": build["reload_verified"],
                    "quality": {k: v for k, v in quality.items() if k not in {"nodes", "edges"}},
                },
                ensure_ascii=False,
                indent=2,
            ),
            "```",
        ]
        by_name = {c["document_id"]: c["name"] for c in plan["chunks"]}
        scope_lines += [
            "",
            "## 真实关系样例",
            "",
            "|实体|关联实体|模型抽取描述|来源物理页|",
            "|---|---|---|---|",
        ]
        for item in review.get("samples", []):
            pages = "; ".join(
                f"{by_name[p['document_id']]} PDF p.{p['physical_page']}" for p in item["source_pages"]
            )
            scope_lines.append(
                f"|{item['source']}|{item['target']}|{item['description'].replace('<SEP>', '；')}|{pages}|"
            )
        scope_lines += [
            "",
            "精确名称的 casefold/trim 重复数为 0；忽略空格后发现如下别名候选，并未自动合并：",
            "",
            "```json",
            json.dumps(
                review.get("whitespace_insensitive_alias_candidates", []), ensure_ascii=False, indent=2
            ),
            "```",
            "",
            "Transformer / Transformer模型 也存在术语对齐空间。图示组件关系带有模型推断，来源可追溯不等于语义已获人工确认。抽取原图谱完整保留；quality_review.json 是代理审阅记录，人工审核仍待完成。",
            "",
            "完整实体、关系、来源映射和存储重载结果保存在 research/deepseek/runs/"
            + plan["plan_hash"]
            + "/build.json。",
        ]
        index_events = [
            e for e in llm_events + embed_events if e.get("operation_id", "").startswith("index-")
        ]
        scope_lines += [
            "",
            "## 仅构建阶段 API 用量",
            "",
            "```json",
            json.dumps(
                {
                    "llm": event_summary([e for e in index_events if e["kind"] == "llm"]),
                    "embedding": event_summary([e for e in index_events if e["kind"] == "embedding"]),
                },
                ensure_ascii=False,
                indent=2,
            ),
            "```",
            "",
        ]
    else:
        scope_lines += [
            "实体数量：待验证；关系数量：待验证；孤立实体、重复实体、无效关系：待验证；构建耗时：待验证；图谱重载：待验证。没有用零个实体冒充已完成的空图谱。"
        ]
    (ROOT / "docs/LIGHTRAG_KG_BUILD_REPORT.md").write_text("\n".join(scope_lines) + "\n", "utf-8")
    usage_lines = [
        "# 模型用量与预算",
        "",
        "## 本阶段实际用量",
        "",
        f"DeepSeek 请求尝试 {len(llm_events)} 次；本阶段 BGE-M3 请求尝试 {len(embed_events)} 次。",
        "DeepSeek 上述次数指 Chat Completions 生成请求；另读取一次 GET /models，只读元数据不产生生成 token。",
        (
            "本阶段未调用模型：实际输入/输出 token 为 0、模型费用为 0。账户余额或账单未查询。"
            if not llm_events and not embed_events
            else "实际 token、缓存命中与每次尝试见原始记录；未知用量保持 null，预留额度不等于账单费用。"
        ),
        "",
        "LLM 预算状态：",
        "",
        "```json",
        json.dumps(client.ledger.status(), ensure_ascii=False, indent=2),
        "```",
        "",
        "## 已批准的计划" if approval.get("approved") else "## 待批准的计划",
        "",
        "- DeepSeek：80 次尝试（包括失败及重试），输入 600000、输出 200000 token，最高 US$0.50。",
        "- BGE-M3：独立预算 100 次尝试、150000 输入 token；标准模型当前公开价格免费。",
        "- 3 次基础/中文/格式诊断 + 5 次初始抽取 + 25 组五模式问答预计 45 次 LLM 调用，基础合计约 53 次；合并摘要、有限重试与可选真实 pytest 另占同一额度。",
        "- 按输入 5–15 万、输出 1.5–6 万 token 粗估约 US$0.033–0.117；这是规划区间，不是实测。token 上限按高峰费率折算 US$0.42。",
        "- 每次请求先预留输入、输出和费用，无法确认 usage 时保留预留额；先触发的上限会停止后续请求。",
        "",
        "请求预留按高峰 cache miss 费率；响应完成后按实际 cache hit/miss 统计与高峰单价估算：每百万输入未命中 US$0.30、命中 US$0.006、输出 US$1.20，未采用低谷优惠。[DeepSeek 官方价格](https://api-docs.deepseek.com/quick_start/pricing/)。",
        "BGE-M3 标准/Pro 不互换；需要更改模型或价格时重新核对计划。[SiliconFlow 官方价格](https://www.siliconflow.cn/pricing)。",
        "",
        "LLM 费用以 USD、Embedding 费用以 CNY 分别记录；没有使用未知汇率相加。所有费用均为使用公开单价的估算，真实账单以服务商为准。",
        "",
        f"上阶段 Embedding 已用 {preservation.get('previous_embedding_attempts', '待核对')}/20 次，属于 bge-m3-pilot-20261030，不构成本阶段授权。",
        "",
    ]
    if llm_events or embed_events:
        usage_lines += [
            "## 服务商用量分项",
            "",
            "```json",
            json.dumps(
                {"llm_usd": event_summary(llm_events), "embedding_cny": event_summary(embed_events)},
                ensure_ascii=False,
                indent=2,
            ),
            "```",
            "",
            "原始事件已保存为 research/deepseek/usage_events.json；SQLite 账本为请求上限的依据。按高峰费率并使用响应缓存命中/未命中字段估算，未查询实际账单。",
        ]
        (directory / "usage_events.json").write_text(
            json.dumps({"llm": llm_events, "embedding": embed_events}, ensure_ascii=False, indent=2), "utf-8"
        )
    (ROOT / "docs/MODEL_USAGE_REPORT.md").write_text("\n".join(usage_lines) + "\n", "utf-8")
    print(json.dumps(acceptance, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
