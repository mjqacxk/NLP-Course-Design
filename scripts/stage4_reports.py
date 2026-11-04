"""Generate stage-four reports from actual artifacts; no model or network clients."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT


def read(name):
    return json.loads((ROOT / "research/stage4" / name).read_text("utf-8"))


def table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
        + ["| " + " | ".join(str(v).replace("|", "/") for v in row) + " |" for row in rows]
    )


def save(name, text):
    (ROOT / "docs" / name).write_text(text.strip() + "\n", "utf-8")


def main():
    audit = read("audit.json")
    ocr = read("ocr_audit.json")
    qa = read("candidate_audit.json")
    plan = read("expansion_plan.json")
    execution = read("expansion_execution_plan.json")
    priority = read("priority_questions.json")
    visual = read("visual_review.json")
    modes = read("diagnostic_comparison.json")["modes"]
    ledger = audit["ledgers"]
    save(
        "STAGE4_AUDIT.md",
        f"""
# 第四阶段：独立审计与交付入口

本阶段新增真实模型请求 **0**，新增模型费用 **0**。40页扩展尚待新授权，未借用第三阶段剩余额度。所有质量准确率和正式检索效果仍待人工金标准。

## 独立核查结果

从 SQLite、GraphML、向量存储和原始日志重新计算：12份PDF、891物理页，890页非空OCR，215,216字符；12份源文件哈希与目录登记一致。原图谱 `{audit["source_index"]}` 为5个Chunk、45实体、46关系、0孤立、0无效自环；91个实体/关系均有可解析的Chunk来源。来源存在不等于语义关系正确。

旧8页BGE索引与5页LightRAG图谱是独立存储，未将语义向量索引当作知识图谱。DeepSeek非思考模式、BGE-M3 1024维配置保留，LLM与Embedding密钥分别从本地配置读取；没有在报告写入密钥。

{table(["项目", "LLM DeepSeek", "BGE-M3"], [["第三阶段请求", ledger["llm"]["attempts"], ledger["embedding"]["attempts"]], ["输入Token", ledger["llm"]["input_tokens"], ledger["embedding"]["input_tokens"]], ["输出Token", ledger["llm"]["output_tokens"], 0], ["构图请求（单独拆出）", 5, 31], ["构图输入 / 输出Token", "9628 / 3805", "3320 / 0"], ["构图估算费用", "USD 0.00500832", "CNY 0"], ["阶段总估算费用", "USD 0.030468264", "CNY 0"], ["失败 / 重试", "0 / 0", "0 / 0"]])}

费用来自持久化请求事件和当时配置单价，是估算上界，未取得供应商账单。另有一次GET模型元数据记录，不属于生成请求。五题×五模式25条真实记录逐条存在；本阶段只重放这些结果。构图原耗时159.036秒。现有测试重新运行结果见 `research/stage4/offline-tests.xml`；浏览器和HTTP结果分别记录，不把离线Mock算成新真实实验。

## 交付文件

- [图谱审核报告](KG_QUALITY_REVIEW.md)：别名层、结构限制、审核指标和来源。
- [OCR风险报告](OCR_QUALITY_AUDIT.md)：891页风险清单与17页抽样观察。
- [候选题审核报告](QA_REVIEW_REPORT.md)：100题自动检查、26题优先集及服务器审核流程。
- [40页具体清单](MULTICHAPTER_PILOT_PLAN.md)：PDF、物理页、印刷页、字符数与选取原因。
- [独立调用预算](EXPANSION_BUDGET.md)：仅批准后执行的构图计划、上限和恢复策略。
- [实验协议](EXPERIMENT_PROTOCOL.md)：论文复现与课程验证分开，五模式、指标、消融及假设。
- [实际结果边界](STAGE4_TEST_RESULTS.md)：真实旧记录重放、离线测试与验收状态。

后端审核记录为 `data/review.sqlite`，与原始抽取分开；浏览器入口为“质量与评测”，也可访问 `http://127.0.0.1:8765/#quality`。旧版审核页保留在 `/api/review/legacy`。

## 证据与版本

官方 LightRAG 1.5.7，对应源码存档提交 `28ff1b05f2ac3f3e6fa14dd2cd33656579bd0c9c`。本次代码/核心文件摘要、源PDF哈希和页文本指纹见 `research/stage4/expansion_execution_plan.json`；不依赖未提交的Git工作区状态。原始GraphML快照 SHA256 `{audit["source_snapshot"]}`。

研究报告遵循证据归属、未知值保留和功能/效果区分流程。方法工具出处：Kassis等（2026），[Scientific Agent Skills](https://doi.org/10.48550/arXiv.2609.00065)。该工具出处不提供本项目的实验结果。
""",
    )
    save(
        "KG_QUALITY_REVIEW.md",
        f"""
# 真实图谱质量审核

原始图谱5页、45实体、46关系完整保留。实体类型分布：`{json.dumps(audit["entity_types"], ensure_ascii=False)}`。逐条名称、类型、描述、Chunk ID及来源页在 `research/stage4/graph_items.json`，可通过界面点击原PDF。

## 已完成的代理证据核查

Transformer物理66页同一堆叠模块图中多次标有“Transformer Block”。OCR一处连写为“TransformerBlock”，两实体描述也指向相同组件。因此在派生别名层加入 `TransformerBlock → Transformer Block`。原始GraphML、实体向量、关系向量没有被改写。

{table(["结构指标", "原始", "规范化视图"], [["实体数", 45, 44], ["关系数", 46, 41], ["自环", 0, 0]])}

5条边被汇总，是别名两端归并导致的同端点合并。派生边保留所有原始边ID、各段描述与来源并集，不声称5条原始关系均为语义重复。视图在 `research/stage4/normalized_graph.json`。向量检索仍用原始索引；当前变化仅修正浏览审核层，别名对检索效果的影响尚未实验。

其他候选：Transformer/Transformer模型（上下文概念与类型不同）、多头自注意力/Multi-Head Attention（中英候选）、全连接层/全连接网络（层与网络可能不是同概念）。不自动归并。BERT/Transformer编码器、Self-Attention/Multi-Head Attention、Transformer/Transformer Block保留不同概念，防止过度合并。

噪声或范围不合适的候选包括12x（次数标注）、Mask (opt.)（运算步骤）、论文作者与ACL 2019（文献元数据）、Transformer应用（页标题）。这些节点有可追溯文本，是否属于研究目标中的NLP概念需人工裁决，未擅自删除。OCR英文术语及拼写问题在OCR风险层标记。

官方NetworkX GraphML为无向简单图，原始边无法保存有向平行边；不能把存储端点顺序当作语义方向。方向审核针对关系描述与原图箭头，确有方向错误应保留原边并记录纠正建议。当前缺证据映射0，**无证据关系语义比例未知**。

## 审核协议与指标

界面按课件来源、实体/关系类型轮换样本，避免只看常见概念。建议当前45实体、46关系全审；扩展后每章至少抽5实体和5关系，再补公式、图示、跨章节、多来源、疑似噪声和重复样本，并报告各层覆盖率。初审由一名课程背景审核人标注；争议样本请第二人盲审并记录裁决，不把代理观察算成人工标签。

实体准确率 = 正确实体 /（正确+错误实体）；关系准确率同理。待确认不进入分母，单独报告数量。无证据关系比例 = 人工标为无支持 / 已明确裁决证据支持的关系。别名冲突率 = 明确发现概念冲突的规则 / 人工审核过的活动别名规则，并保留历史规则版本。报告样本量和选择方式，不能外推为全图精度。

当前具名人工样本0，四项比率均为null。代理确认的空格规则不计入人工分母。保存接口为 `/api/quality/graph/review` 与 `/api/quality/aliases`，审核与别名版本追加写入独立SQLite；快照不匹配拒绝写入，别名循环/不存在的实体被拒绝。导出 `/api/quality/export/graph` 与 `/api/quality/export/aliases`。
""",
    )
    save(
        "OCR_QUALITY_AUDIT.md",
        f"""
# 全课件OCR风险审查

全量扫描12份PDF的891物理页：890页有文本，共215,216字符。检查维度全部覆盖。以下是**规则命中的风险页数，不是错误页数或准确率**；同页可命中多项。低字数也可能是正常封面/结束页；图像页不等于有语义图表。

{table(["风险维度", "候选页数"], [(k, v) for k, v in ocr["risk_counts"].items()])}

自动规则包括短文本、公式/数学符号、连写英文和已观察拼写噪声、扫描稀疏页、边界重复行、OCR框行序和二维公式、短碎行、替换/控制/私用字符、矩阵/数值表格。阈值及理由见 `scripts/audit_stage4.py::ocr_risks`。OCR置信度只保留为辅助字段，不作为内容准确率。`table_detection=not_run` 不代表没有表格；异常字符0不代表术语或数学符号正确。

完整清单：`research/stage4/ocr_risks.csv`（891行）和 `ocr_risks.jsonl`，含PDF名、物理页、印刷页、字符数、风险理由、源PDF/页文本哈希和原图URL。界面可筛选全部课件并打开原页。

## 原图抽样核验（代理观察）

选取17页覆盖全部12份PDF，并加抽HMM矩阵、CRF公式、Word2Vec结构/目标、LSTM遗忘门、Attention打分和BERT/GPT结构；不是随机精度抽样，不能产生全库OCR准确率。原图渲染与contact sheets保存在 `research/stage4/visual_samples`。

{table(["PDF", "物理页", "观察"], [(r["name"], r["page"], r["observation"]) for r in visual["samples"]])}

按去空格/大小写与页脚规范化精确文本发现 {len(ocr["cross_pdf_duplicate_groups"])} 组跨PDF重复页面候选。不同文件名不能自动视作不同知识；训练/开发/测试划分应按重复页组隔离，先冻结测试再调规则。已观察lec1物理44与lec2物理21同内容。

优先修复公式应采用“原图+人工校订文本+校订者/日期/源哈希”的侧车文件，不覆盖OCR。当前未重新OCR全库，未将数学错误自动改成猜测的LaTeX。图中的箭头和表格单元格需要人工建立结构化证据后，才适合精确数值问答。
""",
    )
    save(
        "QA_REVIEW_REPORT.md",
        f"""
# 候选评测题审核准备

原始100题JSONL未修改。自动检查：重复ID {qa["duplicate_ids"]}，规范化完全重复题 {len(qa["duplicate_questions"])}，字符相似度≥0.78近重复候选 {len(qa["near_duplicate_candidates"])}，候选证据不存在的物理页 {qa["invalid_candidate_pages"]}，非原文摘录 {qa["inexact_quotes"]}。字符近似未发现重复不代表语义重复已排除。

**100题均缺少人工标准答案、金标准证据和具名批准。** 原候选证据能在OCR找到，不代表语义支持或可判定性通过。候选证据至少一页落在原5页范围的仅{qa["candidate_any_existing5"]}题，落在拟40页范围的{qa["candidate_any_proposed40"]}题；这两个数字不是召回率。其余题不能直接计入相应试点的正常召回评价。

原题类型：`{json.dumps(qa["types"], ensure_ascii=False)}`；缺少单章推理类别已在优先集补齐。语义一致、歧义、答案唯一性、可判定性逐题标为待人工，不能用自动匹配冒充完成裁决。

## 优先26题

覆盖全部7类，{len(priority) - 2}道可答草稿所列证据均属于拟40页，2道拒答题需审核完整范围后确认。草稿从原候选ID派生，修改后的题意、原文摘录工作笔记和证据另存 `research/stage4/priority_questions.json`，不覆盖原100题，也未写入已审核金标准。

{table(["ID", "类型", "待审问题"], [(r["id"], r["question_type"], r["question"]) for r in priority])}

## 操作与质量门槛

在“质量与评测→评测题审核”填审核人，选择题目，可采用待审草稿；对照原PDF，改写简洁参考答案，缩小金标准摘录到直接支持的句子/公式。标明物理页，不能拿印刷页作API定位。图箭头/公式题须看原图，必要时拒绝或改写。

后端保存Question、Reference Answer、Question Type、Source Document/Page、Gold Evidence、Review Status、Reviewer Notes、审核人/日期及版本。批准要求非空答案、合法题型、真实源页和逐字OCR摘录；拒答必须确认范围无证据。源PDF摘要和范围指纹随批准记录保存。来源存在的自动校验不能替代人工语义判定。并发修改旧版本返回409。

记录持久化 `data/review.sqlite`，可导出全部或已批准JSONL；原始候选不改写。正式运行器再次核对人工批准、源哈希、实际索引页、摘录在索引块中完整保留及拒答范围。未审核、越界或尚未建立索引会在模型调用前失败。当前正式gold数量0，未计算Recall、MRR、nDCG或答案质量分数。
""",
    )
    save(
        "MULTICHAPTER_PILOT_PLAN.md",
        f"""
# 多章节40页候选试点

40个物理页、40个结构Chunk，覆盖8份课件/主题。cl100k编码计7419个带来源头Token；这些不是DeepSeek精确计费Token。原5页复用，新增35个Chunk、6749个cl100k文本Token，新增文本UTF8共16676字节。

所有文本来自已保存的真实OCR。完整机器清单为 `config/kg_expansion.json` 与 `research/stage4/expansion_plan.json`，每页包含源PDF与OCR文本摘要。页码均为物理PDF页；印刷页单独列出。

{table(["PDF", "物理页", "印刷页", "字符", "复用种子", "选取原因"], [(p["name"], p["page"], p["printed_slide"] or "—", p["characters"], "是" if p["reuse_seed"] else "否", p["selection_reason"]) for p in plan["pages"]])}

## 工作区与范围

旧5页图谱 `{audit["source_index"]}` 与旧8页语义索引保留。新索引 `{execution["index_id"]}` 位于 `data/indexes/{execution["index_id"]}/{execution["index_id"]}`。已进行无费用的种子文件拷贝及来源映射复制；这只是五页种子，不是40页构图完成。未将新索引切换为默认Web问答。

20个稳定批次，每次最多2个新Chunk，按文档分组。旧5页的向量、图与Chunk ID保持兼容，不重新支付抽取/向量化。禁止混用不同模型/参数/Chunk策略的种子。页文本或代码指纹变化使旧计划授权失效。

公式/图示页选入用于暴露真实质量问题，不能假定其OCR已经正确。LSTM物理78页实际是Stacked RNN；模型类别以图文证据为准。课程事实与外部知识真实性分开，LLM训练课件的一些配置/历史陈述仍需课程审核人确认。

全量891页应等待本试点的人工错误分析、稳定性与成本记录，再分主题批准。先校订高风险公式/术语，去除目录和结束页，按重复页组控制评测泄漏。不要从5页或40页直接外推出全库准确率或调用成本。
""",
    )
    caps = plan["caps"]
    rng = plan["estimated_range"]
    save(
        "EXPANSION_BUDGET.md",
        f"""
# 第四阶段独立构图预算（待明确批准）

计划哈希 **`{execution["plan_hash"]}`**；目标索引 **`{execution["index_id"]}`**。只构建清单40页中的35个新Chunk，并持久化/重载，20批；复用原5页。**不包含批量问答、LLM评判、别名向量重建或全891页索引。**

## 单价与估算依据

2026-10-31读取[DeepSeek官方价格](https://api-docs.deepseek.com/quick_start/pricing/)，deepseek-flash / DeepSeek-V4.1-Flash-1017，峰时每百万输入（未命中缓存）US$0.30、输出US$1.20、缓存命中输入US$0.006。按峰时未命中保守估算，不预先享受低谷/缓存折扣。模型参数仍为非思考、temperature0、单次输出≤4096、输入保守预留≤32768。当前文档是1M上下文/384K最大输出，项目使用更小上限。

[SiliconFlow官方价格页](https://siliconflow.cn/pricing)显示标准`BAAI/bge-m3`免费，`Pro/BAAI/bge-m3`不同；执行前重查，若不再免费停止，不切换Pro。BGE预算为本阶段独立额度，不借用上阶段8次或图谱阶段余额。

原构图仅5次LLM抽取，平均输入1925.6、输出761 Token/Chunk，31次BGE含100次文本向量化/更新，耗时159.036秒；55次总LLM中包括诊断和问答，不能按40/5放大55次。新35块cl100k文本平均192.8Token，且涉及更多公式、实体密度及跨章汇总。以下区间包含抽取、可能的描述汇总与有限重试，属于工程估算区间，非统计置信区间；真实计费仍看usage。

{table(["项目", "估算区间", "硬上限"], [["DeepSeek尝试次数", str(rng["llm_attempts"]), caps["llm_requests"]], ["输入Token", str(rng["input_tokens"]), caps["input_tokens"]], ["输出Token", str(rng["output_tokens"]), caps["output_tokens"]], ["DeepSeek估算费用USD", str(rng["usd"]), caps["usd"]], ["BGE尝试次数", str(rng["embedding_attempts"]), caps["embedding_requests"]], ["BGE输入Token", "需实际统计", caps["embedding_input_tokens"]], ["BGE费用CNY", 0, 0], ["模型并发", 1, 1], ["单次HTTP失败重试", "最多1次", "所有尝试均计入额度"]])}

输入/输出Token硬上限按峰价最多约US$0.528，金额再单独限制US$0.60；任一请求数/Token/金额预留不足立即停止，可能提前于其他上限。大幅密度变化也不会自动提高上限。未知usage/中断请求保留最坏预留，重启不清零。预计构图约20–60分钟（外推工程区间，尚无40页实际耗时）。

## 恢复与停止

LLM预算ID `stage4-40-build-llm-v1`；BGE预算ID `stage4-40-build-bge-v1`。请求事件在持久化SQLite，授权绑定来源、索引、代码/core指纹和不可变限额。原阶段账本只读审计，不重新分配。

批次journal为 `data/stage4_batches.sqlite`，运行锁阻止并行构图。每批先记录running，官方`ainsert_custom_chunks`维护同Chunk集合的幂等journal，完成后检查结构和来源并记录complete；已完成批次跳过。中断/失败默认停止，必须显式`--resume-failed`恢复原操作。成功真实抽取响应及向量按模型/索引/输入哈希保存于`stage4_build_cache.sqlite`，恢复使用成功缓存；不把缓存当成新增请求。收到响应前崩溃的未知调用无法保证不重复，仍保留费用预留且不无限重试。

每批来源不完整、无效关系、超额或异常都停止后续批次。Ctrl+C可中断；创建`data/stage4.stop`可在下批前停止；清除停止标记后仍受原限额与授权约束。全部预期Chunk映射齐全才标为ready，最后使用官方存储重载并验证。

## 命令

零费用：`.venv\\Scripts\\python.exe scripts/expand_knowledge.py`。本轮已运行`--prepare-seed`，未授权调用。

只有用户批准此哈希后，执行者才可记录`--record-approval {execution["plan_hash"]}`，再传入`--allow-model-calls`；不带批准文件即使设置调用参数也会拒绝。限额、代码或来源变化必须生成新计划并重新批准。比较实验需要人工gold后单独`--dry-run`生成campaign提案及新授权，不能复用此构图授权。
""",
    )
    save(
        "STAGE4_TEST_RESULTS.md",
        f"""
# 第四阶段实际验证结果

## 新增模型调用

0次。DeepSeek账本仍55次/92594输入/13155输出，估算USD0.030468264；原图谱BGE账本仍57次/4281输入，CNY0。原语义试点额度未消耗。40页真实构图、真实恢复、扩展后的模式比较尚未执行。

## 已付费旧记录的零费用重放

来自原 `research/deepseek/runs/6e273870910702a5/retrieval.json` 的25条真实功能记录；脚本 `python -m research.replay_diagnostics` 未实例化模型客户端。每模式仅5题、一次观测，无人工gold，也非随机重复效率基准，不能给出效果排序。

{table(["模式", "真实样本", "平均秒", "P95秒", "LLM请求", "BGE请求", "输入/输出Token", "估算USD"], [(m, r["n"], f"{r['mean_latency_s']:.3f}", f"{r['p95_latency_s']:.3f}", r["llm_requests"], r["embedding_requests"], f"{r['input_tokens']}/{r['output_tokens']}", f"{r['estimated_cost_by_currency']['USD']:.8f}") for m, r in modes.items()])}

P95为样本线性插值，n=5不稳定。费用差受供应商缓存命中影响，不是模式本身定价差。LLM调用包含关键词抽取；构图成本单独为5次LLM+31次BGE，不藏入某一个查询组。检索指标、答案准确率、faithfulness与citation accuracy均为null。

## 离线与Web验证

新增测试覆盖：别名来源合并/循环拒绝、原图谱不变、审核持久化与快照冲突、gold精确页文校验、拒答范围、旧全库索引假设修复、持久化调用缓存与批次锁、官方核心断点续跑/失败恢复/完成跳过/重载、五模式实验运行器原始结果与断点续跑、人工裁决来源限制。官方核心测试模型为确定性Fixture，向量非语义，均在临时目录；不是真实模型质量结果。

测试日志以 `research/stage4/offline-tests.xml` 为准。前端 `npm run build` 通过。浏览器验证真实45/46实体关系、44/41别名视图、跨课件证据、26题待审草稿及Word2Vec物理30/印刷40原图跳转；没有写入假人工批准。后台HTTP验证见 `http_validation.json`。截图在 `docs/screenshots/stage4-*`。

## 验收状态

G1通过（原索引、原功能离线回归/真实旧记录/当前只读加载）；G2通过（891页风险扫描+17页代理原图抽查，非全页人工校订）；G3通过（审核工具）；G4通过（100题自动检查进入人工流程，gold仍0）；G5通过（40页具体清单）；G6通过（新预算提案及持久化上限）；G7待授权和真实执行（离线恢复测试通过不能替代）；G8框架离线通过、正式效果待gold与新授权；G9通过（raw/manifest/账本/来源版本）；G10以preservation.json和完整回归结果为准。
""",
    )
    print("Generated 7 stage4 reports; protocol maintained separately")
    if (ROOT / "research/stage4/real_build_result.json").exists():
        from scripts.report_stage4_build import main as actual_build_reports

        actual_build_reports()


if __name__ == "__main__":
    main()
