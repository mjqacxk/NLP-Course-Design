# 基于 LightRAG 的自然语言处理课程知识图谱增强智能问答系统

LightRAG-Enhanced Knowledge Graph Question Answering System for NLP Education

**2026-11-04 研究整改：** 同40页新增 BM25 / BGE / RRF 三组文本基线，完善研究标签、证据指标、失败处理与双评工具。完整回归160项通过、2项真实API测试跳过，本轮新增模型请求0。详见 [整改报告与八组实验协议](docs/RESEARCH_RECTIFICATION.md)。优先从 [推荐18题人工审核](http://127.0.0.1:8765/#review)开始；正式Gold仍为0。以下阶段记录保留各自历史范围。

**第六阶段：** [打开金标准审核](http://127.0.0.1:8765/#review)，优先逐题审核18道推荐题。支持原图、得分点编辑、自动保存、明确批准、独立拒答集与哈希冻结；操作及本地验收见 [审核指南](docs/STAGE6_REVIEW_GUIDE.md)。当前尚无人工获批题集，本阶段没有新增模型调用。

[答案盲审](http://127.0.0.1:8765/#grading)支持按得分点评分、随机隐藏模式、引用核对、断点恢复和揭示后导出五模式汇总；现可使用离线练习，正式评分等待获批实验的真实结果，失败任务也保留。

本项目直接使用工作区中的真实课程 PDF。应用包含智能问答、知识图谱、课程知识库和研究实验四个页面，后端调用官方 `lightrag-hku==1.5.7`。

**当前支持真实语义检索及 DeepSeek / LightRAG 图谱问答。** 全部 12 份课件保留离线原文检索，8 页 BGE-M3 语义索引保持独立；另在获批的 5 个实际 PDF 页建立了 45 实体、46 关系的真实图谱。五种官方模式完成 25 组真实验证，Web Mix 问答和 PDF 引用跳转通过。本阶段不代表全部 891 页已向量化或完成论文效果实验。当前结果见 [真实验收](docs/REAL_RAG_TEST_RESULTS.md)，前期记录见 [Embedding 验收](docs/EMBEDDING_TEST_RESULTS.md)。

## DeepSeek / 真实图谱第三阶段

已使用 `deepseek-flash` 非思考模式、SiliconFlow `BAAI/bge-m3` 和官方 v1.5.7 完成 5 页真实试点。68 项离线测试通过，原有 44 项全部保留；G1–G10 在试点范围内通过。图谱的来源与结构通过自动检查，答案质量仍需人工审核；已记录空格差异的实体别名候选。

用户已批准本阶段独立上限：DeepSeek 80 次 / 输入 60 万 / 输出 20 万 token / US$0.50，BGE-M3 100 次 / 输入 15 万 token。CLI 与 Web 共享持久化账本。原有 8 页语义索引、密钥和上阶段 8 次剩余额度均保留；不自动扩大到全库。

零费用入口：`.\.venv\Scripts\python.exe scripts/deepseek_pilot.py plan`。具体配置、已批准预算及 G1–G10 状态见：

- [DeepSeek 接入](docs/DEEPSEEK_INTEGRATION.md)
- [图谱构建范围与结果](docs/LIGHTRAG_KG_BUILD_REPORT.md)
- [真实验收状态](docs/REAL_RAG_TEST_RESULTS.md)
- [模型用量与预算](docs/MODEL_USAGE_REPORT.md)
- [研究验证记录](research/REAL_LIGHTRAG_VALIDATION.md)

## 启动

当前机器已安装依赖并构建前端。在 PowerShell 中运行：

```powershell
cd 'E:\project\NLP课程设计'
powershell -ExecutionPolicy Bypass -File scripts/start.ps1
```

打开 [本地学习平台](http://127.0.0.1:8765)。端口可通过 `-Port 其他端口` 修改，默认仅监听本机。

全新安装：

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
```

环境与 OCR 缓存保存在项目的 `.venv/`、`data/`，不需要 Redis、Neo4j、Docker 或云数据库。原始 `课件/` 文件保留不变，不自动提交到 Git 或上传云端。

## 验证与复现

```powershell
.\.venv\Scripts\python.exe -m pytest -q --junitxml=research/test-results.xml
.\.venv\Scripts\python.exe scripts/audit.py
.\.venv\Scripts\python.exe scripts/index_courses.py
.\.venv\Scripts\python.exe scripts/validate_offline.py
```

最后一条默认只显示索引计划，不调用模型。`audit.py` 首次对图片课件执行本地 OCR，随后按文件哈希复用逐页缓存，中断后可继续。

真实实验的配置、人工审核、执行及图表生成流程见 [安装与模型配置](docs/INSTALLATION.md)、[实验设计](research/EXPERIMENT_DESIGN.md)。没有人工审核标签时，实验程序会拒绝将候选题作为金标准。

## 真实 Embedding 配置

Embedding 使用 `.env` 的 `EMBEDDING_API_KEY`（兼容 `EMBEDDING_BINDING_API_KEY`）、`EMBEDDING_BASE_URL=https://api.siliconflow.cn/v1`、`EMBEDDING_MODEL=BAAI/bge-m3`、`EMBEDDING_DIM=1024`。请求使用 float 数组，不发 dimensions，不允许失败后降级为 Mock。

`EMBEDDING_CALLS_ENABLED` 与 LLM 的 `MODEL_CALLS_ENABLED` 完全分开。CLI 和 Web 共享持久化的 20 次请求试点上限，包含失败与重试；服务重启不能重置。没有自动全库向量化或图谱构建。

```powershell
# 默认只生成来源与 token 计划，不发 API 请求
.\.venv\Scripts\python.exe scripts/embedding_diagnostics.py
# 获得小规模调用授权后显式执行；成功后不会自动重复请求
.\.venv\Scripts\python.exe scripts/embedding_diagnostics.py --allow-model-calls
```

详见 [配置说明](docs/EMBEDDING_SETUP.md)、[成本报告](docs/EMBEDDING_COST_REPORT.md)、[后续 DeepSeek 阶段](docs/EMBEDDING_NEXT_STEPS.md)。API Key 仅由后端读取，示例文件保持空白。

## 项目导航

|内容|入口|
|---|---|
|初始项目审计|[PROJECT_AUDIT](docs/PROJECT_AUDIT.md)|
|课件清单与解析统计|[COURSE_MATERIAL_INVENTORY](docs/COURSE_MATERIAL_INVENTORY.md)|
|架构与接口|[ARCHITECTURE](docs/ARCHITECTURE.md)|
|使用与演示|[USER_GUIDE](docs/USER_GUIDE.md)、[DEMO](docs/DEMO.md)|
|论文阅读与源码对应|[PAPER_REVIEW](research/PAPER_REVIEW.md)、[映射表](research/PAPER_IMPLEMENTATION_MAPPING.md)|
|源码版本与验证范围|[REPRODUCTION_NOTES](research/REPRODUCTION_NOTES.md)|
|固定候选评测集|`research/datasets/candidates.jsonl`、[审核表](research/datasets/REVIEW_TABLE.md)|
|研究总报告|[FINAL_RESEARCH_REPORT](research/FINAL_RESEARCH_REPORT.md)|

## 实现边界

- 原文搜索使用 SQLite FTS5；这是可离线使用的词项检索功能，单独标明，不属于 LightRAG 质量实验。
- 语义搜索使用真实 BGE-M3 和独立 NanoVectorDB 试点索引；分数是余弦相似度，不是正确率。命中结果可定位 PDF 物理页并查看原图。
- LightRAG 五模式直接走官方算法，生产系统没有假模型或硬编码示例图谱。
- 测试模型仅存在于 `tests/`，使用临时数据库和临时图谱，不混入课程知识库。
- 图片型 PDF 使用 RapidOCR。保留识别框和置信度，公式、表格结构和图形含义仍需查看原页，不能把 OCR 置信度当成文字准确率。
- 研究报告记录可核查结果和待完成项，不把论文报告的数字当成本项目实测结果。


## 第四阶段：质量审核与扩展准备

进入 Web 的“质量与评测”，可核对真实实体关系、修改派生别名规则、审查891页OCR风险、审核100道候选题及26道优先草稿，并查看已有真实五模式结果与来源。审核保存在本地 `data/review.sqlite`，支持JSONL与历史导出；旧候选和原始抽取不覆盖。

[审计与交付入口](docs/STAGE4_AUDIT.md) · [40页具体计划](docs/MULTICHAPTER_PILOT_PLAN.md) · [新增调用预算](docs/EXPANSION_BUDGET.md) · [实验协议](docs/EXPERIMENT_PROTOCOL.md) · [真实/离线验证边界](docs/STAGE4_TEST_RESULTS.md)。

本阶段已按明确批准的独立预算完成40页真实构图：40块、239实体、254关系，持久化、检查点续跑与官方重载通过。新增DeepSeek 35次、估算USD0.02634，BGE 156次。原5页/8页索引保留，默认付费问答仍使用原5页配置。正式质量评测还需要人工批准的gold与单独实验预算。

## 第五阶段：分层审核与正式基线准备

新增“基线与审核”页面（`/#baseline`）：50实体+50关系的分层随机样本，以及各20项风险定向样本；四级人工裁决独立持久化。26题当前40页集合、100题全课件候选、6题拒答候选分开审核/导出，代理草稿不自动成为Gold。

[阶段验收](docs/STAGE5_ACCEPTANCE.md) · [图谱质量](docs/GRAPH_QUALITY_REPORT.md) · [题集审核](docs/EVALUATION_DATASET_REVIEW.md) · [五模式协议](docs/FIVE_MODE_EXPERIMENT_PLAN.md) · [独立实验预算](docs/EXPERIMENT_BUDGET.md)。

真实正式比较需要至少15道具名人工批准、范围匹配且涵盖多类型的可答题，以及新的精确预算授权。`python -m research.stage5_experiments` 默认只检查/生成提案；旧额度不复用。图表可通过 `python -m research.stage5_charts` 零费用重放历史真实记录，不能当作40页新实验。
