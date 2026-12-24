# 开发历程归档（截至 2026-11-08）

本文保留各阶段当时的状态与预算，已由 [当前交付说明](RELEASE_COMPLETION.md) 取代。历史中的待审核、待修订和计划不构成当前发布版任务。

# 面向 NLP 课程课件的图谱增强检索问答系统

项目将课程原文、官方 LightRAG、BGE-M3 与本地 Qwen3-4B 接入来源可追溯的学习平台。

**B+C 联合交付已完成。** [整合报告 PDF](../output/pdf/NLP课程设计报告_BC整合版.pdf) · [可编辑正文](BC_INTEGRATED_REPORT.md) · [运行与八分钟答辩指南](BC_DELIVERY_GUIDE.md) · [详细审查与改进措施](BC_EXCELLENCE_REVIEW_AND_PLAN.md)。新增 120 题自主复核、18 道公式原图复核、80 题两组消融及 27 题四组课程读者对照；项目新增「B+C 联合审核」页面。仅原文与原文加图谱的词项＋引用为 68/80 与 69/80，图谱额外收益未确认；语义初审反例单独保留。565 项后端测试、5 项前端测试与构建通过，完成干净环境与浏览器验收。所有自主审核仍标为 Silver。

**2026-11-08 课程评测扩至 120 道 Silver。** 新增 53 道覆盖 12 份课件。两子查询检索在新页跨 PDF 子集上找齐参考页由 2/11 提到 4/11，问答得分点完整度未提升。17 道同范围对照中，BGE 找齐证据 16 道，官方 LightRAG Hybrid 为 14 道。[题集和实验验收](COURSE_BENCHMARK_CONFIRMATION.md)

**2026-11-08 全课问答后续轮次验收。** 学习记录、原页收藏、断线恢复、独立章节图谱和公式原图补注已上线。103 道 Silver 题冻结，56 道新确认题完成 BM25、BGE 与 RRF 对照。保留全部 168 份答案，RRF 和角色约束候选均未通过本轮科研发布门槛。558 项离线回归和隔离目录恢复通过。可从 [本地学习空间](http://127.0.0.1:8767/) 查看当前版本，详见[科研与工程验收](COURSE_ROUNDS_ACCEPTANCE.md)和[首轮交付](FULL_COURSE_ANSWER_STAGE1.md)。

**2026-11-08 章节图谱与证据编号。** 知识图谱页新增第 12 讲独立试点，4 页、35 实体、25 关系均可查看出处。原文片段编号在 12 个新页面上把有据陈述保留数从 6 条提高到 11 条，仍有一条方向误判，候选保留在研究阶段。 [章节验收与对照结果](CHAPTER_GRAPH_AND_SPAN_VERIFICATION.md)

**2026-11-08 全课语义检索。** 已发布 12 份课件的 890 页本地 BGE-M3 文本索引，实测断点续建、发布和回退；现用于全课文本问答，图谱问答继续使用原有 40 页。另完成 30 条新来源陈述的结构化核验对照，记录了漏检降低与误拒增加的取舍。 [索引、验收和科研结果](COURSE_TEXT_EXPANSION.md)

**2026-11-08 回答质量与体验。** 新增可选的逐条证据校验、实时阶段反馈和分段耗时，修复手机端历史对话入口。两版本地对照和排序回放保存了误拒答与评分反例，尚未证实新的稳定算法收益。545 项自动测试通过、2 项跳过，桌面与手机完成浏览器点击检查。[结果与复查方法](ANSWER_QUALITY_OPTIMIZATION.md)

**课程数值迁移（2026-11-08）。** 新增独立三页真实图谱及可追踪的数值校验页面，保存原回答、校验结果与 PDF 来源。六道 Silver 题原始 naive/mix 均为 3/6，概率与百分点适配后的事后回放均为 5/6，另保留 BERT 数字误读失败。五模式、来源跳转和移动界面通过浏览器点击检查；532 项自动测试通过、2 项跳过。范围、原始结果和复查方法见 [课程数值迁移报告](COURSE_NUMERIC_TRANSFER.md)。

**80 题固定主测试已完成。** 在四域 16 份新来源文件上完成 80 题 × 3 方法、240 份真实本地答案。原文优先相对原 Hybrid 的“参考短语命中且引用对应原文”从 29/80 提高到 69/80，差值 +50.0 个百分点，来源聚类 95% 区间 [40.0,60.0]；Naive 为 68/80。单独短语命中为 59/80 → 73/80，保留 1 题退步和评分误差记录。699 条正式本地响应核验通过，复跑新增请求 0，190 个受保护文件未变化。该实验验证短事实与直接原文引用的专项打包改进，四域综合题缩小复现另行报告。 [题量依据、结果、反例与复跑](COURSE_EFFECT_STUDY.md)

**2026-11-07 课程设计交付已完成。** 12 份课件支持原文查找，40 页真实图谱接入本地 Qwen3-4B 和 BGE-M3 问答，支持 PDF 原页定位。四方法对比已保存 52 份答案和 80 项模型核验。BGE-M3 完整参考页命中 9/10，图谱原版和融合均为 8/10。四域全量实验已暂停并保存断点。 [课程设计交付报告](COURSE_DESIGN_DELIVERY.md) · [启动与展示流程](DEMO.md)

**四域本地缩小复现已完成。** 在 UltraDomain 四域的 16 个原文块上运行朴素向量检索与官方 LightRAG，完成 16 题、32 份答案和 32 次交换顺序的四维评判。总体偏好为朴素向量胜 10 题、LightRAG 胜 2 题、换序分歧 4 题。结果、原始响应和本地复跑步骤见 [四域缩小复现实验](FOUR_DOMAIN_MINI_REPRODUCTION.md)。

以下保留历史科研实验记录。

**四域题库已扩充。** 新增 80 道候选，来自 16 份新文档。28 道通过初审，52 道保留修订标记；已导出开发 11 题和验证 17 题，按文档隔离。 [题目清单、来源及版本](EVIDENCE_QUESTION_BANK.md)

**原文优先打包对照已完成。** 复用四域小图谱，用 12 道新编原文锚点题比较同一批检索候选的打包方式。Hybrid 的参考要点命中从 11/12 到 12/12，命中要点并引用对应原文从 8/12 到 10/12；Naive 在这批短事实题上为 12/12。 [策略、两项改善与复跑方法](EVIDENCE_PRIORITY_IMPROVEMENT.md)

**追加新文档复核完成。** 固定该策略，在四域各一份新文档上的 8 道题中，命中要点并引用对应原文从 5/8 到 8/8，Naive 为 8/8。24 份答案与 83 条本地模型响应已核验，复跑新增请求为 0。 [新文档复核详情](EVIDENCE_PRIORITY_IMPROVEMENT.md)

**500 题大样本复核完成（2026-11-06）。** 在新取得且与历史支持来源隔离的 500 道公开人工标注题上，本地 Qwen3-4B 的强阅读器 F1 为 63.85%（原方法 56.17%），差值 +7.68 个百分点，来源聚类 97.5% 区间 [4.63,10.77]。上下文证据候选在相同强阅读器上提高到 66.28%，差值 +2.43，区间 [0.94,4.13]；相对简单标题修复的额外收益未获确认。另完成固定 80 题子集的第二模型检查、35 项输入诊断和 20 项中文课程功能检查。1421 次真实本地推理，云端 0 次；337 项离线测试通过、2 项跳过。见 [完整协议、结果与反例](LARGE_LOCAL_STUDY.md)。该结果属于组件验证，完整 LightRAG 论文复现仍在推进。

**阅读器改进获得独立确认（2026-11-06）。** 在第二批 100 道来源隔离的新题上，同模型同证据下，问题类型与主体约束 Prompt 的 F1 从 54.42% 提高到 62.21%，差值 +7.79 个百分点，来源聚类 95% 区间 [1.71,14.15]。推荐配置已用于后续本地短答案研究；日期守卫的主要假设未获支持，未作为算法创新。新增 400 次本地研究推理、零云端调用，324 项离线测试通过、2 项跳过。见 [研究结果、反例与配置](READER_IMPROVEMENT_REPORT.md)。

**自主审核与本地实验（2026-11-06）。** 已冻结公开验证 100 题/测试 200 题，完成 300 题证据评测及 36 题 × 4 方法的 144 项真实本地问答。RTX4060 8GB 上运行 Qwen3-4B Q4，155 次推理、云端调用 0；新候选测试 F1 低于来源连接对照，保留负面结果。课程 26 题自主审核后冻结 10 题 Silver，16 题进入自动修订队列；研究无需等待人工批准。详见 [自主审核与本地实验](AUTONOMOUS_LOCAL_RESEARCH.md)。

**图谱上下文真实消融（2026-11-06）。** 复用已封存图谱完成三种打包方式的 72 项任务（69 份新答案，3 项原构图失败保留）。按问题排序关系的全题 F1 与原方法持平，桥接题改善被比较题退步抵消；HyDE 仍更强。DeepSeek 69 次，峰价估算 US$0.03383，无新增构图或 Embedding。287 项离线测试、前端测试及构建通过；新界面浏览器点击受操作设置阻挡。见 [完整消融与错误分析](GRAPH_CONTEXT_STUDY.md)。

**独立真实问答（2026-11-06）。** 24 题 × 7 方法已记录全部 168 项任务，165 份方法答案、3 项失败，23 个独立图谱建成。桥接主比较 EM +6.25 个百分点但区间包含零，唯一差异是并列答案顺序；F1 未提升，HyDE 为更强基线。模型尝试 400 次、峰价预算占用 US$0.28567（含未知预留）。275 项离线测试通过、2 项跳过，浏览器实测已恢复。见 [完整模型试点结果](HOTPOT_MODEL_PILOT_RESULTS.md)。

**外部组件验证（2026-11-05）。** 来源选择器在 HotpotQA 外部 500 题上的双支持段落命中率为 61.6%，精确标题对照 47.8%，差值 +13.8 个百分点，聚类 95% 区间 [10.14,17.64]。协议在验证数据访问前冻结，600 题已独立重算；模型调用为 0。比较题存在负面结果，完整 LightRAG 问答提升尚待验证。见 [来源选择实验报告](EVIDENCE_SELECTION_STUDY.md)。

**真实模型试点（2026-11-05）。** 已完成 12 道开发题 × 6 方法、72 份真实答案，DeepSeek 96 次 / BGE 36 次；峰价预算占用 US$0.06465，按实际时段估算 US$0.03232。查询锚定变体未获支持，保留负面结果；新增只读答案比较、引用定位与独立预算进度。248 项离线测试通过、2 项跳过。范围、指标和复现材料见 [真实模型试点报告](REAL_MODEL_PILOT_REPORT.md)。

**独立基线推进（2026-11-05）。** 新增独立 Naive/HyDE 向量检索，建立 GraphRAG 0.3.6 隔离环境并通过官方结构流程与 CLI 离线预演，验证 RQ-RAG 官方三条控制路径。回归 233 项通过、2 项跳过，本轮模型请求为 0。GraphRAG 的 LanceDB 版本偏离、RQ 权重未加载及正式实验缺口见 [独立基线与验收](INDEPENDENT_BASELINES.md)。

**论文执行链与外部验证（2026-11-05）。** 完成 751 题开发对照及新读取的 Biology 220 题外部检索验证，RRF 相对分块基线未获支持；负面结果已保存。新增公共题集冻结、AB/BA 统计、断点日志和现代官方核心适配器；真实论文模型实验尚未执行。回归 226 项通过、2 项跳过，新增 UI 的浏览器验收因操作设置关闭待完成。详情见 [论文复现进展](PAPER_REPRODUCTION_PROGRESS.md)。

**公共基准准备（2026-11-05）。** 已取得 UltraDomain 四域 177 份去重文档、768 条随附问答，完成 751 个不同问题的无模型 BM25 辅助诊断；原论文 500 道综合题尚未取得。新增独立研究入口、125 题网格与 AB/BA 评判契约，最终回归 209 项通过、2 项跳过。实际资源、结果与未完成条件见 [公共基准准备](PUBLIC_BENCHMARK_PREPARATION.md)。

**科研与工程双主线（2026-11-05）。** 本轮新增 40 页独立研究输入快照和实验运行副本，统一运行与研究状态，修复早期候选记录和当前 Gold 的入口混淆，并降低关闭模型时的状态检查开销。最终离线回归 196 项通过、2 项跳过，前端 2 项测试与构建通过；模型调用为 0。现状、共同验收与下一阶段并行安排见 [双主线实施计划](DUAL_TRACK_PLAN.md)。

**2026-11-05 整改。** 完成检索反例复现与排序修正、26 道候选题建议、八方法匿名评测与导出契约、别名结构消融及课程报告草稿。人工 Gold、冻结与正式质量实验均为 0。查看 [整改对照与复现](RECTIFICATION_FOLLOWUP.md) 和 [课程报告草稿](COURSE_DESIGN_REPORT_DRAFT.md)。

| 当前资源 | 实际范围 |
| --- | --- |
| 已导入资料 | 12 份课件，891 个 PDF 物理页 |
| 原文检索 | 890 个具有可检索词项的 OCR 页，返回语料版本 |
| 全课语义检索及文本问答 | 890 个非空 OCR 页，本地 BGE-M3 检索与 Qwen3-4B 生成 |
| LightRAG 图谱问答 | 本地 40 页 / 40 Chunk，239 实体 / 254 关系，533 个本地 BGE-M3 向量 |
| 保留的历史云端索引 | 8 页语义索引、5 页图谱索引；课程演示使用独立本地工作区 |
| 研究快照 | 原始 40 页图谱及所有公开研究断点完整保留 |
| 课程审核 | 26 题完成自主审核，10 题冻结 Silver、16 题待修订；人工 Gold 为 0 |
| 本轮公开题 | 500 道新人工标注题；第二模型 80 题是其中子集 |
| 历史功能诊断 | 5 题 × 5 模式，保留 25 条记录 |

原有八方法课程对比工具按统一的 40 页清单使用 naive、local、global、hybrid、mix、BM25、BGE、HYBRID_TEXT。当前自主研究使用发布方人工标注的公共题与单独标识的课程 Silver，不再以人工批准为推进前提；历史人工 Gold 流程保留。需要云端批量调用的新范围仍按具体预算授权，当前本地研究不消耗旧额度。模型调用可用状态由问答页显示。

从 [研究工作区](http://127.0.0.1:8765/#research)查看冻结样本、完整结果、简单控制和逐题证据。[金标准审核](http://127.0.0.1:8765/#review)及[答案盲审](http://127.0.0.1:8765/#grading)保留可选人工核验、恢复和导出。以下章节记录既有试点的模型、预算与历史范围。

## DeepSeek / 真实图谱第三阶段

已使用 `deepseek-flash` 非思考模式、SiliconFlow `BAAI/bge-m3` 和官方 v1.5.7 完成 5 页真实试点。68 项离线测试通过，原有 44 项全部保留；G1–G10 在试点范围内通过。图谱的来源与结构通过自动检查，答案质量仍需人工审核；已记录空格差异的实体别名候选。

用户已批准本阶段独立上限：DeepSeek 80 次 / 输入 60 万 / 输出 20 万 token / US$0.50，BGE-M3 100 次 / 输入 15 万 token。CLI 与 Web 共享持久化账本。原有 8 页语义索引、密钥和上阶段 8 次剩余额度均保留；不自动扩大到全库。

零费用入口：`.\.venv\Scripts\python.exe scripts/deepseek_pilot.py plan`。具体配置、已批准预算及 G1–G10 状态见：

- [DeepSeek 接入](DEEPSEEK_INTEGRATION.md)
- [图谱构建范围与结果](LIGHTRAG_KG_BUILD_REPORT.md)
- [真实验收状态](REAL_RAG_TEST_RESULTS.md)
- [模型用量与预算](MODEL_USAGE_REPORT.md)
- [研究验证记录](../research/REAL_LIGHTRAG_VALIDATION.md)

## 启动

当前机器已安装依赖并构建前端。在 PowerShell 中运行：

```powershell
cd 'E:\project\NLP课程设计'
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_course_demo.ps1
```

打开 [本地学习平台](http://127.0.0.1:8765)。脚本使用本地 Qwen3-4B 和 BGE-M3，云端调用关闭；端口可通过 `-Port 其他端口` 修改，默认仅监听本机。展示步骤见 [课程演示](DEMO.md)。原 `scripts/start.ps1` 仍保留原有环境启动方式。

全新安装：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

环境与 OCR 缓存保存在项目的 `.venv/`、`data/`，不需要 Redis、Neo4j、Docker 或云数据库。原始 `课件/` 文件保留不变，不自动提交到 Git 或上传云端。

## 验证与复现

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\verify_review_workspace.py -q
node --test frontend/tests/reviewState.test.mjs
npm --prefix frontend run build
.\.venv\Scripts\python.exe -X utf8 scripts\rectification_offline.py --output tmp\offline-observations.json
```

自动回归通过临时存储运行，并隔离外部网络。最后一条用现有目录与图谱复现本地排名和别名结构对照。来源、测试记录、实验预览、回滚和浏览器人工验收清单见 [整改交付](RECTIFICATION_FOLLOWUP.md)。

## 真实 Embedding 配置

Embedding 使用 `.env` 的 `EMBEDDING_API_KEY`（兼容 `EMBEDDING_BINDING_API_KEY`）、`EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1`、`EMBEDDING_MODEL=BAAI/bge-m3`、`EMBEDDING_DIM=1024`。请求使用 float 数组，不发 dimensions，不允许失败后降级为 Mock。

`EMBEDDING_CALLS_ENABLED` 与 LLM 的 `MODEL_CALLS_ENABLED` 完全分开。CLI 和 Web 共享持久化的 20 次请求试点上限，包含失败与重试；服务重启不能重置。没有自动全库向量化或图谱构建。

```powershell
# 默认只生成来源与 token 计划，不发 API 请求
.\.venv\Scripts\python.exe scripts/embedding_diagnostics.py
# 获得小规模调用授权后显式执行；成功后不会自动重复请求
.\.venv\Scripts\python.exe scripts/embedding_diagnostics.py --allow-model-calls
```

详见 [配置说明](EMBEDDING_SETUP.md)、[成本报告](EMBEDDING_COST_REPORT.md)、[后续 DeepSeek 阶段](EMBEDDING_NEXT_STEPS.md)。API Key 仅由后端读取，示例文件保持空白。

## 项目导航

|内容|入口|
|---|---|
|初始项目审计|[PROJECT_AUDIT](PROJECT_AUDIT.md)|
|课件清单与解析统计|[COURSE_MATERIAL_INVENTORY](COURSE_MATERIAL_INVENTORY.md)|
|架构与接口|[ARCHITECTURE](ARCHITECTURE.md)|
|使用与演示|[USER_GUIDE](USER_GUIDE.md)、[DEMO](DEMO.md)|
|论文阅读与源码对应|[PAPER_REVIEW](../research/PAPER_REVIEW.md)、[映射表](../research/PAPER_IMPLEMENTATION_MAPPING.md)|
|源码版本与验证范围|[REPRODUCTION_NOTES](../research/REPRODUCTION_NOTES.md)|
|固定候选评测集|`research/datasets/candidates.jsonl`、[审核表](../research/datasets/REVIEW_TABLE.md)|
|研究总报告|[FINAL_RESEARCH_REPORT](../research/FINAL_RESEARCH_REPORT.md)|

## 实现边界

- 原文搜索使用 SQLite FTS5；这是可离线使用的词项检索功能，单独标明，不属于 LightRAG 质量实验。
- 语义搜索使用真实 BGE-M3 和独立 NanoVectorDB 试点索引；分数是余弦相似度，不是正确率。命中结果可定位 PDF 物理页并查看原图。
- LightRAG 五模式直接走官方算法，生产系统没有假模型或硬编码示例图谱。
- 测试模型仅存在于 `tests/`，使用临时数据库和临时图谱，不混入课程知识库。
- 图片型 PDF 使用 RapidOCR。保留识别框和置信度，公式、表格结构和图形含义仍需查看原页，不能把 OCR 置信度当成文字准确率。
- 研究报告记录可核查结果和待完成项，不把论文报告的数字当成本项目实测结果。


## 第四阶段：质量审核与扩展准备

进入 Web 的“质量与评测”，可核对真实实体关系、修改派生别名规则、审查891页OCR风险、审核100道候选题及26道优先草稿，并查看已有真实五模式结果与来源。审核保存在本地 `data/review.sqlite`，支持JSONL与历史导出；旧候选和原始抽取不覆盖。

[审计与交付入口](STAGE4_AUDIT.md) · [40页具体计划](MULTICHAPTER_PILOT_PLAN.md) · [新增调用预算](EXPANSION_BUDGET.md) · [实验协议](EXPERIMENT_PROTOCOL.md) · [真实/离线验证边界](STAGE4_TEST_RESULTS.md)。

本阶段已按明确批准的独立预算完成40页真实构图：40块、239实体、254关系，持久化、检查点续跑与官方重载通过。新增DeepSeek 35次、估算USD0.02634，BGE 156次。原5页/8页索引保留，默认付费问答仍使用原5页配置。正式质量评测还需要人工批准的gold与单独实验预算。

## 第五阶段：分层审核与正式基线准备

新增“基线与审核”页面（`/#baseline`）：50实体+50关系的分层随机样本，以及各20项风险定向样本；四级人工裁决独立持久化。26题当前40页集合、100题全课件候选、6题拒答候选分开审核/导出，代理草稿不自动成为Gold。

[阶段验收](STAGE5_ACCEPTANCE.md) · [图谱质量](GRAPH_QUALITY_REPORT.md) · [题集审核](EVALUATION_DATASET_REVIEW.md) · [五模式协议](FIVE_MODE_EXPERIMENT_PLAN.md) · [独立实验预算](EXPERIMENT_BUDGET.md)。

真实正式比较需要至少15道具名人工批准、范围匹配且涵盖多类型的可答题，以及新的精确预算授权。`python -m research.stage5_experiments` 默认只检查/生成提案；旧额度不复用。图表可通过 `python -m research.stage5_charts` 零费用重放历史真实记录，不能当作40页新实验。
