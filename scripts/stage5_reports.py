"""Stage-five evidence reports and conditional budget; never calls models."""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.chunking import make_chunks
from backend.config import Settings
from backend.expansion import expansion_settings
from backend.store import Store, now
from research.stage5_experiments import settings_for


def table(headers, rows):
    return "\n".join(
        ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
        + ["| " + " | ".join(str(v).replace("|", "/") for v in row) + " |" for row in rows]
    )


def main():
    s = Settings()
    out = s.root / "research/stage5"
    store = Store(s.data_dir)

    def read(name):
        return json.loads((out / name).read_text("utf-8"))

    graph = read("graph_audit.json")
    data = read("datasets.json")
    verification = read("verification.json")
    tests = verification["tests"]
    gold = verification["formal_human_gold"]
    budget = settings_for(expansion_settings(s), 75, False)
    proposal = {
        "created_at": now(),
        "approved_human_answerable_questions": gold,
        "authorized_queries": 0,
        "status": "not_executable_until_human_gold_and_new_explicit_approval",
        "conditional_scenario": {
            "answerable_questions": 15,
            "modes": 5,
            "repeats": 1,
            "queries": 75,
            "expected_llm_requests": 135,
            "estimated_input_tokens": [300000, 675000],
            "estimated_output_tokens": [22500, 75000],
            "estimated_usd_peak_no_cache": [0.117, 0.2925],
            "llm_caps": {
                "requests": budget.max_calls,
                "input_tokens": budget.llm_input_cap,
                "output_tokens": budget.llm_output_cap,
                "usd": budget.llm_usd_cap,
            },
            "embedding_caps": {
                "requests": budget.embed_max_calls,
                "input_tokens": budget.kg_embedding_token_cap,
                "cny": 0,
            },
            "max_http_retries": 1,
            "concurrency": 1,
            "refusal_queries": "separate optional block, not silently added",
        },
        "price_sources": [
            "https://api-docs.deepseek.com/quick_start/pricing/",
            "https://www.siliconflow.cn/pricing",
        ],
        "price_basis": "DeepSeek peak .30 input /1.20 output /.006 cache-hit USD per million; standard BGE free, recheck before approval",
    }
    (out / "budget_proposal.json").write_text(json.dumps(proposal, ensure_ascii=False, indent=2), "utf-8")
    extractions = {}
    config = expansion_settings(s)
    for strategy in ["structure", "fixed"]:
        config.strategy = strategy
        chunks = []
        for doc_id in sorted({p["document_id"] for p in config.kg_scope["pages"]}):
            chosen = {p["page"] for p in config.kg_scope["pages"] if p["document_id"] == doc_id}
            pages = [p for p in store.pages(doc_id) if p["page"] in chosen]
            groups = []
            for page in pages:
                if not groups or groups[-1][-1]["page"] + 1 != page["page"]:
                    groups.append([])
                groups[-1].append(page)
            for group in groups:
                chunks.extend(make_chunks(doc_id, group, config))
        extractions[strategy] = {
            "chunks": len(chunks),
            "chunk_tokens": config.chunk_tokens,
            "overlap": config.overlap,
            "grouping": "selected pages split into physically contiguous runs before chunking; no invented intermediate source pages",
        }
    (out / "ablation_plans.json").write_text(
        json.dumps(
            {
                "status": "planning_only_no_calls",
                "chunking": extractions,
                "alias_layer": "2 candidate mappings; original239/254 vs view237/249; vectors unchanged",
                "alias_rebuild": "independent clone; regenerate affected entity/relation vectors and possible summaries; no full re-extraction assumed",
                "alias_preliminary_cost_usd": [0, 0.03],
                "chunk_rebuild_preliminary_cost_usd": [0.04, 0.16],
                "approval": "C/D each require exact affected-record manifest, current prices and new budget approval; not authorized",
            },
            ensure_ascii=False,
            indent=2,
        ),
        "utf-8",
    )
    with (out / "current40_review.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "question",
                "reference_answer",
                "question_type",
                "difficulty",
                "sources",
                "evidence",
                "page_previews",
                "codex_notes",
                "review_status",
            ],
        )
        writer.writeheader()
        for row in data["current40"]:
            writer.writerow(
                {
                    **{
                        k: row.get(k, "")
                        for k in [
                            "id",
                            "question",
                            "reference_answer",
                            "question_type",
                            "difficulty",
                            "codex_notes",
                            "review_status",
                        ]
                    },
                    "sources": " ; ".join(
                        e.get("document_name", e["document_id"]) + " PDF " + str(e["page"])
                        for e in row["gold_evidence"]
                    ),
                    "evidence": "\n\n".join(e["quote"] for e in row["gold_evidence"]),
                    "page_previews": " ; ".join(
                        "http://127.0.0.1:8765" + e["image_url"] for e in row["gold_evidence"]
                    ),
                }
            )

    def doc(path, text):
        target = s.root / path
        target.parent.mkdir(exist_ok=True, parents=True)
        target.write_text(text.strip() + "\n", "utf-8")

    gates = [
        (
            "G1",
            "待完成",
            "接口/重载检查通过；浏览器工具仍报告关闭，不能代替实际点击验收；旧语义新问题查询也未调用API",
        ),
        ("G2", "通过", "239实体、254关系全部自动风险审查；语义正确性未知"),
        ("G3", "工具通过", "50+50随机及20+20定向样本、四级标签、保存/恢复/修改/导出；人工标签仍为0"),
        ("G4", "材料通过", "26题含答案草稿、类型/难度、物理页、原文、原图入口和Codex意见"),
        ("G5", "流程通过", "40页/891页/独立拒答集合隔离；拒答范围语义判定待人工"),
        ("G6", "离线通过", "五模式运行器经官方LightRAG核心Fixture契约验证，非真实效果实验"),
        ("G7", "通过", "空结果、重复证据、重复Gold、缺Gold与非法K等指标测试通过"),
        (
            "G8",
            "离线通过",
            "独立campaign、持久化预算、单写入锁、暂停/续跑/未知任务不自动重付费；真实实验未授权",
        ),
        ("G9", "通过", "论文方法、版本差异、课程迁移与效果边界分开报告"),
        ("G10", "通过", "107旧文件、PDF、OCR、既有索引、密钥配置及账本未改变"),
    ]
    (out / "acceptance.json").write_text(
        json.dumps(
            {
                "checked_at": now(),
                "gates": [{"id": i, "status": status, "detail": detail} for i, status, detail in gates],
                "new_model_calls": verification["new_model_calls"],
                "formal_human_gold": gold,
                "formal_scores": None,
            },
            ensure_ascii=False,
            indent=2,
        ),
        "utf-8",
    )
    doc(
        "docs/STAGE5_ACCEPTANCE.md",
        f"""
# 第五阶段验收与交付

2026-10-31。当前完成零费用开发与验收准备，**新增模型请求0、费用0**。独立读盘仍为40 Chunk、239实体、254关系；原5页45/46图谱和8×1024语义向量保持完整。重新读取阶段四账本核实35次DeepSeek、68540输入/19899输出Token、估算USD0.026339808，以及156次BGE/21259输入Token。没有把报告文字当成独立核验。

**{tests.get("passed")}项离线测试通过、{tests.get("skipped")}项真实API测试跳过**；前端生产构建通过。全部旧90项测试保留。独立HTTP/文件/账本证据见research/stage5/verification.json，Fixture仅位于临时目录。

{table(["验收", "状态", "证据边界"], gates)}

## 当前阻挡条件

浏览器工具最初报告Work设置关闭。用户回复已启用后，重新初始化仍返回相同限制；尚未实际执行扩展节点/关系点击及PDF跳转，因此G1保持待完成。没有通过其他自动化绕过设置，也没有把HTTP统计写成浏览器通过。服务重启后API显示239/254、45/46一致；旧语义仅做本地向量重载，不新增Embedding请求。

人工批准的当前范围可答金标准为 **{gold}题**，正式实验运行 **0次**，正式质量分数null。下一步先在“基线与审核”具名审核至少15道多类型可答题，单独确认拒答范围；然后生成精确预算提案并取得新授权。现在不要求重复填密钥，也不申请借用旧额度。

## 已交付

- [图谱风险与抽样](GRAPH_QUALITY_REPORT.md)
- [评测题与审核集合](EVALUATION_DATASET_REVIEW.md)
- [五模式实验协议](FIVE_MODE_EXPERIMENT_PLAN.md)和[条件预算](EXPERIMENT_BUDGET.md)
- [论文复现状态](../research/LIGHTRAG_REPRODUCTION_STATUS.md)、[基线与消融](../research/BASELINE_EVALUATION_PLAN.md)、[错误分析](../research/ERROR_ANALYSIS.md)

Web入口：http://127.0.0.1:8765/#baseline。新增审核记录独立保存data/stage5_review.sqlite；第四阶段审核记录只读继承，不改写原标签或原始图谱。图表重放自第三阶段真实25条记录，标明五页历史范围，不能当成40页新实验。
""",
    )
    doc(
        "docs/GRAPH_QUALITY_REPORT.md",
        f"""
# 图谱质量：自动风险与人工审核分离

实际快照SHA256 `{graph["snapshot"]}`；原始239实体、254关系全部检查，无破坏性修改。原始数据和规范化视图分开保存。当前所有人工质量比率未知。

{table(["自动风险候选", "记录数（可重叠）"], sorted(graph["risk_counts"].items()))}

无来源映射0、无效关系0、越界物理页0、空描述0；孤立实体1：华中农业大学。GraphML为无向简单图，同一无序端点只能保留一条存储边，因此“存储未重复”不能证明原抽取没有语义重复或方向错误。

空格/大小写候选：`{graph["exact_duplicate_candidates"]}`；近名称候选{len(graph["near_name_candidates"])}对；术语字典候选：`{graph["synonym_candidates"]}`。TransformerBlock/Transformer Block与SoftMax/Softmax已在独立视图形成2条代理规则，原239/254保持不变，视图237/249不是检索性能结果。

19项元数据/用途候选包括作者、组织和学校，不能全部标错。12x是次数标注，Mask(opt.)是计算步骤，可能对结构问题有用；作者可能支持文献溯源；学校名称是孤立的标识候选。Wf的类型other是异常类型候选，但可能是有效遗忘门参数。41个名称非OCR逐字匹配也可能是合理同义归纳，不能自动视为幻觉。134项公式来源需原图核验。

## 抽样与标签

固定随机种子20261031。以每条记录来源中排序首个document_id作为唯一抽样层，按章节均衡分配，在层内随机抽50实体、50关系；每项记录stratum_N、stratum_n及入选概率。再从未入选且有风险的记录中各取20项定向样本，**分别报告**。全量493项和2组别名候选均可回查；样本含真实原文、PDF名、物理页和原图入口。

正确、错误、部分正确、无法判断四级标签具名追加持久化，可重新裁决。严格Entity/Relation Precision定义为正确/(正确+部分正确+错误)，无法判断不入分母，部分正确另列数量；无证据关系比率和OCR噪声比率仅对明确回答该维度的样本计算。别名归并正确率使用单独的别名裁决分母。无标签为null，不能为0。定向结果只描述定向样本；随机样本结果也先报告各层覆盖，未做人口加权或全图推断。

审核入口“基线与审核→分层图谱审核”；材料graph_audit.json包含原名称、原描述、来源和风险；派生规则及前后变化见stage4/real_normalized_graph.json；人工标签和修改历史在stage5_review.sqlite，不覆盖原图或向量。需要根据原文判断关系支持、方向、过度推断、类型和课程用途。
""",
    )
    doc(
        "docs/EVALUATION_DATASET_REVIEW.md",
        f"""
# 评测数据集审核

原100题与第四阶段26题均保留。A=current40的26题（24道可答草稿+2道待确认拒答）；B=full891的100题（未来全库候选）；R=refusal的6道独立课程外/缺条件候选。三套独立保存，不将未入库章节计为40页正常召回失败。字面术语未命中不是语义无证据证明，R集仍需人工确认。

原100题规范化重复/近重复候选未发现，候选页和摘录存在性通过；100题缺少人工标准答案，语义一致、歧义、多解、公式图示依赖和推理条件需逐题确认。不能把候选页匹配当成可答性通过。26题已检查全部24道可答草稿的证据确在当前40页；数学下标、表格和图箭头同时提供原页入口。

{table(["ID", "类型", "难度", "题目", "物理证据页"], [(r["id"], r["question_type"], r["difficulty"], r["question"], "；".join(e.get("document_name", e["document_id"]) + " " + str(e["page"]) for e in r["gold_evidence"]) or "待确认范围无证据") for r in data["current40"]])}

完整答案草稿、逐字证据、原页URL、Codex意见、状态存于current40_candidates.jsonl和current40_review.csv；网页可预览/修改/批准/拒绝。Codex观察和自动校验不自动升级为人工金标准。批准要求具名审核、明确答案、合法难度/题型、合法物理页、精确摘录、范围一致；拒答另需完整范围无证据确认。源PDF哈希、范围指纹、日期及版本随批准保存。

目前正式可用人工可答题{gold}道。建议先批准至少15道，覆盖至少3类，再冻结问题与证据版本；其余保留待审。当前40页以外的已批准全库题也不导入A集。人工可直接在第五阶段导出approved JSONL，后端正式运行器再次验证，不能仅改review_status字符串骗过人工来源检查。
""",
    )
    doc(
        "docs/FIVE_MODE_EXPERIMENT_PLAN.md",
        r"""
# 五模式公平比较与执行

研究范围为当前冻结40页，索引88cd4d771166d7de；五组naive/local/global/hybrid/mix分别使用文本向量、实体局部、关系全局、双层联合、双层加文本向量。统一DeepSeek deepseek-flash（记录实际response_model/fingerprint）、BGE-M3 1024、同题/同Prompt course-grounded-v1、temperature0、总上下文6000、top_k10、chunk_top_k8、实体/关系各1500、rerank关闭。检索机制天然不同，不能声称实际上下文Token相同；保存实际检索实体、关系和块。离线构图成本单列：阶段四估算USD0.026339808，原五页种子另有USD0.00500832，不把构图成本隐藏到某个查询模式。

固定随机种子20261031，每次重复内随机化同题模式次序。首批正式建议15道可答题×5模式×1次；资源允许时单独批准3次重复。新repeat实际调用API；暂停/重放使用已有任务不算新独立重复。供应商缓存命中记录并报告，不将其成本差当作模式质量收益。

正式入口：

```powershell
.\.venv\Scripts\python.exe -m research.stage5_experiments --dataset research/stage5/reviewed-current40-v1.jsonl --output research/stage5/runs/formal40-v1 --index-id 88cd4d771166d7de --modes naive local global hybrid mix --repeats 1
```

默认只校验/生成campaign_proposal.json。当前Gold不足会在任何请求前拒绝。批准精确campaign后，将完整提案加approved:true及批准依据记录在本地data/stage5_experiment_authorization.json，再显式传--allow-model-calls。使用stage5-<plan_hash>-llm/bge独立ID，绝不借用构图或旧试点额度。诊断可用--kind diagnostic及未审草稿，但仍须独立调用授权，所有检索/答案质量指标为null；现在未执行。

逐任务文件包含问题ID、模式、重复号、模型/索引/Prompt、答案、完整检索证据、物理来源、输入/输出Token、请求数、分币种估算成本、延迟、错误与时间戳。requests目录保留原始请求JSON和完整API响应JSON（包括错误响应）；不记录认证头，真实密钥精确脱敏。manifest固定源码/索引/数据集/环境版本。summary和图表来自raw结果，不只留汇总。

在输出目录创建STOP会在当前任务后暂停；移除后原配置续跑。所有已有任务（包括错误和running_unknown）默认不重付费执行；未知任务需先检查账本和响应，不能把崩溃后的不确定调用当成没花费。SQLite单写锁和持久化模型预算限制并发与消耗。HTTP最多重试1次，所有尝试计入额度。任一错误停止后续任务；异常也保存使用量。

检索用物理页为单位，官方返回块顺序展开并去重，K=8，人工Gold页集合计算Recall/MRR/二元nDCG。空结果有Gold时为0；无Gold为null；拒答单列。引用页出现只证明定位，不证明证据充分或回答正确。Answer Accuracy、Faithfulness、Citation Accuracy、Unsupported Answer Rate用独立人工逐答裁决；research/import_judgments.py按原答案SHA256匹配，保留原答案不改写。语义分数不能用词面EM/F1替代。

运行器离线契约已走通官方核心五种机制，并测试暂停、重放、错误/未知任务保留；Fixture不是40页真实实验。historical图表只有原五页25条真实功能诊断，非本阶段正式分数。所有缺失分数保留null。图表导出PNG/SVG、CSV及变换manifest，可在基线页面查看；没有人工评分时不画“零准确率”柱。
""",
    )
    doc(
        "docs/EXPERIMENT_BUDGET.md",
        f"""
# 第五阶段实验预算（未授权）

实际人工批准可答题 **{gold}道**；当前可提交正式运行次数 **0**；本阶段新增请求/费用 **0**。不足15道Gold时不申请或自动执行正式批量问答。

## 条件场景，不能视作授权

若冻结15道多类型可答Gold，五模式各一次共75次问答，预计DeepSeek约135请求（naive每题生成1次，其余通常关键词+生成各1次）。预计输入30万–67.5万、输出2.25万–7.5万Token，按峰时未命中缓存估算USD0.117–0.2925。上下文密度和输出长度改变会影响费用，不从构图页数线性推算问答开销。

{table(["硬上限", "条件场景值"], [["DeepSeek请求（含重试）", budget.max_calls], ["LLM输入Token", budget.llm_input_cap], ["LLM输出Token", budget.llm_output_cap], ["LLM金额USD", budget.llm_usd_cap], ["BGE请求", budget.embed_max_calls], ["BGE输入Token", budget.kg_embedding_token_cap], ["BGE金额CNY", 0], ["并发", 1], ["HTTP重试", 1]])}

DeepSeek官方价格按每百万未缓存输入USD0.30、输出1.20、缓存命中0.006；标准BAAI/bge-m3为免费（不是Pro），以执行前再次核价为准。公开文档重查HTTP200记录在source_recheck.json；不发送聊天/Embedding请求来核价。持久化预算在每次请求前预留，未知usage保留最坏预留，重启不清零；任一上限不足停止。实际发票费用未取得，所有金额标估算。

拒答6题或3次重复不包含在这75次中。人工Gold数量、范围、模型、Prompt、源码和索引冻结后，运行器生成精确提案，再提交实际批准题数、请求/Token/金额和计划哈希取得明确批准。LLM评判、别名/分块重建均须另行预算。当前两个旧阶段余额均未使用。
""",
    )
    doc(
        "research/LIGHTRAG_REPRODUCTION_STATUS.md",
        """
# 原论文方法复现与课程迁移状态

原论文Guo等，LightRAG: Simple and Fast Retrieval-Augmented Generation，Findings EMNLP2025，DOI10.18653/v1/2025.findings-emnlp.568；[ACL](https://aclanthology.org/2025.findings-emnlp.568/)，[官方仓库](https://github.com/HKUDS/LightRAG)。原论文全文已存research/sources，附录9.1核对GPT-4o-mini、1200分块、gleaning1、四领域各125题及交换答案顺序的四维LLM偏好评估。

本工程官方1.5.7存档提交28ff1b05f2ac3f3e6fa14dd2cd33656579bd0c9c；早期参考提交eeded24b42b518a3dfbb96276b3afee1e613cc6f。没有证据证明后者就是发表结果对应提交。原模型/Embedding精确快照、公开基准资源与历史依赖尚未全部齐备；未运行原论文公共基准，因此不声称完整复现论文结果。

课程迁移已真实构图40页239实体254关系，使用DeepSeek/BGE，与论文模型和数据不同；structure900/overlap100、gleaning0及mix模式属于当前工程配置。功能、持久化、来源、离线契约可验证，不替代人工语义质量和正式效果比较。现代版本运行成功不是原论文结果复现。

B研究赛道材料暂按内部研究报告准备，具体赛事模板与统计要求尚未提供，不猜测。下一步冻结人工Gold、批准课程基线，再据误差决定一个可检验改进。公共基准方法复现应在独立环境/预算记录资源缺项和补丁。

图表与报告流程工具出处：Kassis, T., Agarwal, V., He, Y., Patel, D., Brueckner, A. M. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. [DOI](https://doi.org/10.48550/arXiv.2609.00065)。本轮重查arXiv元数据，未见期刊版本；该工具出处不是本项目实验结果来源。
""",
    )
    doc(
        "research/BASELINE_EVALUATION_PLAN.md",
        f"""
# 课程可信基线与消融计划

正式基线尚未运行：先人工批准至少15题，多类型且所有证据位于当前40页；拒答另成组。控制条件与执行入口见[五模式协议](../docs/FIVE_MODE_EXPERIMENT_PLAN.md)，费用见[预算](../docs/EXPERIMENT_BUDGET.md)。当前没有算法收益结论。

| 消融 | 假设与单变量 | 索引与费用条件 |
| --- | --- | --- |
| A naive对图谱模式 | 图谱对关系/跨章题可能增加证据覆盖，也可能引入噪声 | 同一语料和生成配置；单列离线构图成本，新问答预算 |
| B local/global/hybrid | 双层联合可能改善完整性，可能增加无关上下文 | 同一原始索引，记录实际实体/关系/Token |
| C 别名归并 | 规范化可减少术语身份分裂，但可能错误合并 | 独立克隆原图；原239/254和视图237/249只是身份变化；更新受影响实体/关系向量及可能的摘要，不能只改UI后测检索 |
| D 分块 | 页结构可能保留来源，固定分块可能改变上下文 | structure900与fixed900、overlap100，逐物理连续页段处理；单独1200参数敏感性，不与策略一起变化 |

零费用实际分块计数：structure={extractions["structure"]["chunks"]}块，fixed900={extractions["fixed"]["chunks"]}块。选择页不连续，禁止把跨越未选页的start-end伪称全部入库；已按连续页段计算。C初步费用量级USD0–0.03，D完整重抽取初步USD0.04–0.16，只是准备区间；精确受影响清单、请求/Token/金额上限和新授权就绪前不执行，也不复用旧剩余额度。

先用基线误差分类：OCR、别名/归并、关系、检索遗漏、截断、生成无支持、引用错误，再决定H1“术语规范化改善别名问题覆盖且不增加错误归并”或H2“章节结构对跨章题有益”。开发题调规则、冻结测试题评价，跨PDF重复内容按组隔离；不根据测试结果补规则后回报同一测试提升。模式切换不是新算法创新。负结果同样保留。
""",
    )
    doc(
        "research/ERROR_ANALYSIS.md",
        """
# 错误分析：证据状态

当前没有人工图谱标签或正式40页答案裁决，因此不能给出错误率、准确率或模式优劣。自动风险是待审候选，不是错误标签。

- TransformerBlock/Transformer Block：物理66页空格身份分裂；原图保留，独立视图记录合并。
- SoftMax/Softmax：大小写候选；不同任务上下文不自动证明是不同函数。
- 华中农业大学：Word2Vec物理29页的孤立学校标识；是否排除取决于课程概念任务范围。
- 12x、Mask(opt.)：结构图标注，可能支持层数/计算步骤问题，不按名字批量删除。
- Devlin等作者和组织：文献元数据可能真实有证据，但不必都是核心NLP概念。
- Wf类型other：遗忘门参数可能合理，类型分类需审核。
- 非字面OCR名称：可能是同义归纳，也可能是OCR或抽取幻觉，需逐条核图。
- 无向关系：存储端点顺序不等于语义方向；根据描述、箭头和原文裁决。

每个错误案例应保存样本/问题ID、模式、答案SHA256、原始断言、检索证据、来源页、错误类别、审核人、状态及修正说明。网页“基线与审核→错误案例”汇总已标错/部分正确图谱、拒绝的问题与真实执行失败；目前为空不能解读为零错误。

历史25条五模式真实功能记录只支持当时的来源/机制诊断。其小样本延迟和缓存价格差不能证明40页质量收益；现在的图表保留所有25个观测及CSV、来源SHA和变换说明。正式答案质量只在人工裁决后分析。
""",
    )
    print(
        json.dumps(
            {
                "reports": 8,
                "formal_human_answerable_gold": gold,
                "new_model_calls": 0,
                "conditional_queries": 75,
                "conditional_usd_cap": budget.llm_usd_cap,
                "chunk_ablation": extractions,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
