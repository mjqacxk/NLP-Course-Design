"""Generate honest E-gates and cost reports from actual pilot and test records."""
import json
import sqlite3
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT, Settings
from backend.semantic import SemanticService
from backend.store import Store
from scripts.embedding_diagnostics import BATCH, usage_summary


def main():
    s = Settings()
    directory = ROOT / "research/embedding"
    plan = json.loads((directory / "plan.json").read_text("utf-8"))
    result_path = directory / "results.json"
    result = json.loads(result_path.read_text("utf-8")) if result_path.exists() else {}
    original = {(c.get("classname"), c.get("name")) for c in ET.parse(ROOT / "research/test-results.xml").iter("testcase")}
    offline_path = directory / "offline-tests.xml"
    cases = list(ET.parse(offline_path).iter("testcase")) if offline_path.exists() else []
    passed = {(c.get("classname"), c.get("name")) for c in cases if c.find("failure") is None and c.find("error") is None and c.find("skipped") is None}
    skipped = sum(c.find("skipped") is not None for c in cases)
    live_path = directory / "live-test.xml"
    live_cases = list(ET.parse(live_path).iter("testcase")) if live_path.exists() else []
    live_passed = sum(c.find("failure") is None and c.find("error") is None and c.find("skipped") is None for c in live_cases)
    browser_path = directory / "browser_validation.json"
    browser = json.loads(browser_path.read_text("utf-8")) if browser_path.exists() else {}
    browser_source_verified = bool(browser.get("image", {}).get("complete") and browser.get("image", {}).get("width", 0) > 0 and "#page=20" in browser.get("source_url", ""))
    workspace_path = directory / "workspace_validation.json"
    workspace = json.loads(workspace_path.read_text("utf-8")) if workspace_path.exists() else {}
    service = SemanticService(s, Store(s.data_dir))
    status = service.status()
    events = []
    with sqlite3.connect(s.data_dir / "embedding_usage.sqlite") as db:
        for row in db.execute("SELECT event FROM attempts WHERE budget_id=? AND event IS NOT NULL", (s.embed_budget_id,)):
            events.append(json.loads(row[0]))
    usage = usage_summary(events)
    steps = result.get("steps", {})
    checks = [
        ("E1", "真实连接", steps.get("basic", {}).get("status") == "passed"),
        ("E2", "1024 维有效向量", steps.get("basic", {}).get("dimension") == 1024 and steps.get("basic", {}).get("all_finite") is True),
        ("E3", "真实课件语义检索", result.get("status") == "passed" and len(result.get("comparisons", [])) == 5),
        ("E4", "PDF 来源映射", result.get("steps", {}).get("persistence", {}).get("status") == "passed" and browser_source_verified),
        ("E5", "现有功能与测试", original <= passed),
        ("E6", "LightRAG Embedding 接口", steps.get("lightrag_embedding_interface", {}).get("status") == "passed"),
    ]
    summary = {"gates": [{"gate": g, "name": n, "passed": bool(v)} for g, n, v in checks],
               "offline_passed": len(passed), "offline_skipped": skipped,
               "explicit_live_tests_passed": live_passed, "browser_source_verified": browser_source_verified,
               "original_tests_preserved": len(original & passed), "campaign_usage": usage,
               "model_state": status, "knowledge_graph_built": False, "llm_calls": 0}
    (directory / "acceptance.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")
    lines = ["# Embedding 测试与验收结果", "", "使用当前原始结果和请求账本生成，不将 Mock、真实 API、文本向量索引与知识图谱合并。", "",
             "|Gate|验收项|状态|", "|---|---|---|"]
    lines += [f"|{g}|{n}|{'通过' if v else '待完成'}|" for g, n, v in checks]
    lines += ["", f"离线测试通过 {len(passed)} 项，跳过 {skipped} 项；原有 {len(original)} 项中保持通过 {len(original & passed)} 项。",
              f"另行显式执行真实集成测试 {live_passed} 项通过（research/embedding/live-test.xml）；仅在 --run-live-embedding 显式启用时执行，默认不会访问模型。", "",
              "## 原有数据与前端检查", "", "```json", json.dumps(workspace, ensure_ascii=False, indent=2), "```", "",
              "## 真实 API 观测", "", "```json", json.dumps(steps, ensure_ascii=False, indent=2), "```", "",
              "## 课件与来源", "",
              f"选用 {plan['page_count']} 个实际 PDF 物理页，计划 {plan['chunk_count']} 个 Chunk。生产图谱未构建，DeepSeek 未调用。",
              "试点只包含白名单页，不能认为全部课程已完成语义索引。来源文档哈希、物理页、OCR 片段、官方清理后的 chunk ID 均存于独立索引清单。", ""]
    if result.get("index"):
        index = result["index"]
        lines += [f"实际索引：{index['completed']} 个向量，维度 {index['dimension']}；构建耗时 {index['elapsed_s']:.4f} 秒；从磁盘重新加载后完成检索。", ""]
        index_usage = usage_summary(index.get("events", []))
        lines += ["仅索引构建的真实 API 用量（不含诊断、测试、查询）：", "", "```json", json.dumps(index_usage, ensure_ascii=False, indent=2), "```", ""]
    lines += ["## Web 与 PDF 原页验证", ""]
    if browser_source_verified:
        lines += [f"浏览器实测问题：{browser['query']}。首个结果与原页状态：", "", "```text", browser["first_result"], "```", "",
                  f"原文件入口：`{browser['source_url']}`。对应 PDF 第 20 页的页面图已完整加载，尺寸 {browser['image']['width']} × {browser['image']['height']}。",
                  "页面同时显示 Embedding 已验证、语义索引 8 页 / 8 片段、LLM 未配置、图谱未建立；LightRAG 问答入口禁用并说明原因。", "",
                  "![真实语义检索](screenshots/embedding-semantic.jpg)", "", "![PDF 第 20 页来源](screenshots/embedding-source-page20.jpg)", ""]
    else:
        lines += ["浏览器 PDF 原页验证尚未完成。", ""]
    lines += ["## 相似度与小型排序比较", ""]
    if "similarity" in steps:
        lines += ["问题：BERT 与 Transformer 有什么关系？", "", "|文本|实际余弦相似度|", "|---|---:|"]
        lines += [f"|{row['label']}：{BATCH[ord(row['label']) - ord('A')]}|{row['cosine']:.8f}|" for row in steps["similarity"]["scores"]]
        lines += ["", "实际排序：" + " > ".join(steps["similarity"]["ranking"]) + "。未强制预期排序。", ""]
    lines += ["|诊断问题|语义检索首个片段|分数|同页候选池关键词首个结果|", "|---|---|---:|---|"]
    for compare in result.get("comparisons", []):
        hit = compare["semantic"][0]
        lexical = compare["lexical_same_pages"]
        reference = f"{lexical[0]['name']} PDF p.{lexical[0]['page']}" if lexical else "无匹配"
        lines.append(f"|{compare['question']}|{hit['name']} PDF p.{hit['page_start']}|{hit['score']:.6f}|{reference}|")
    lines += ["", "语义与关键词比较采用同一 8 页候选池；FTS5 的词频统计仍来自原课程索引，另外保留全课程词项结果作参考。此比较只有诊断用途，没有人工相关性金标准，不能计算可靠的质量提升结论。", "",
              "## 已观察的数值稳定性", "",
              "首次逐元素相等性检查失败：同文本单条/批量的最大分量差约 0.001335，余弦约 0.999947。原失败结果保存在 research/embedding/attempts/。之后验证返回索引排列、B 单文本探针最接近 B 且余弦至少 .999，不再要求浮点逐元素相等。该调整只针对传输/数值诊断，不规定问题检索排序。", "",
              "输入上限以固定 BGE-M3 分词器本地校验，超限和空文本不发请求；没有对服务端 8192/8193 边界发送长文本探针。", "",
              "实际模型响应、原始检索片段和请求事件见 research/embedding/results.json；不保存或打印完整向量到此报告。"]
    (ROOT / "docs/EMBEDDING_TEST_RESULTS.md").write_text("\n".join(lines) + "\n", "utf-8")
    cost = ["# Embedding 试点成本与请求范围", "", "## 调用前计划", "",
            f"8 页 / 8 Chunk；预计成功请求 {plan['planned_success_requests']} 次；固定本地分词器估计总输入 {plan['estimated_local_input_tokens']} token，最长 Chunk {plan['max_chunk_tokens']} token。",
            "本次预算 ID 限制最多 20 次 Embedding HTTP 尝试，CLI、测试及 Web 查询共享 SQLite 账本；不会自动扩额或重启重置。", "",
            "## 实际累计用量", "", "```json", json.dumps(usage, ensure_ascii=False, indent=2), "```", "",
            "上述合计包含初次数值检查失败前的成功请求、继续执行、显式真实集成测试和 Web 查询（若已执行）。错误尝试与重试亦计入请求上限。没有调用 LLM、没有对其余 883 页做向量化、没有启动论文实验。", "",
            "## 价格依据", "",
            "2026-10-30 官方价格页将标准 BAAI/bge-m3 列为免费；Pro/BAAI/bge-m3 是另一模型，本项目不自动切换。[官方价格页](https://www.siliconflow.cn/pricing)。",
            "estimated_cost_cny 为按该公开价格的估算，不是账户账单查询结果；若后续价格或账户规则变化，需重新核对计划。实际 token 以响应 usage 为准，本地计数只作预检。缺失 usage 时保留 null，不用字符数冒充实际用量。"]
    (ROOT / "docs/EMBEDDING_COST_REPORT.md").write_text("\n".join(cost) + "\n", "utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
