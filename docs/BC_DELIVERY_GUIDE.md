# B+C 交付与答辩指南

当前生产修复版：2026-11-13。来源、页范围、并发、恢复、复算和打包修复见 [本轮记录](GAP_REPAIR_COMPLETION_2026-11-13.md)。主报告第9.7–9.9节说明全课图谱及最新工程交付；第9.6节记载历史修复。历史实验按冻结版本解读。

本版把论文复现、课程项目、实验诊断和自己的思考组织成统一成果。原始评分依据只有用户提供的 B、C 两段说明；下列材料是实际交付，不是教师评分承诺。

## 先看这三份材料

1. [B+C 整合报告 PDF](../output/pdf/NLP课程设计报告_BC整合版.pdf)：可阅读与打印的主报告，按用户要求使用项目标题页，不设置身份填写栏。
2. [整合报告可编辑正文](BC_INTEGRATED_REPORT.md)：与 PDF 主体同步生成，方便调整学校格式。
3. [详细审查与改进措施](BC_EXCELLENCE_REVIEW_AND_PLAN.md)：现有成果诊断、优先级、实验设计与验收目标。该文件记录审查时点的计划；本轮落实情况以整合报告和结果文件为准。

## 运行项目

在项目根目录执行：

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_course_demo.ps1 -Port 8768
```

打开 [本地演示](http://127.0.0.1:8768/)。启动脚本使用本地模型与已发布索引。全课文本问答为890页；全课程图谱浏览统一覆盖12讲、271概念和186条关系。40页LightRAG图谱问答与独立章节版本保留为研究历史。若已存在同端口服务，脚本会复用；更新后需要重启对应服务才能加载新后端。

在全课文本模式中，可把两个独立问题分两行输入，分别以 `（1）` 和 `（2）` 开头，并用问号结尾。输入框使用 Shift+Enter 换行。系统分别检索并在每部分保留来源，适合演示 Word2vec 两种架构与 BERT 两项预训练任务。指定不存在的 PDF 物理页并要求仅使用该页时，系统会明确拒答。

课程题库现有 240 道练习，可按题干关键词或课件名筛选。新增 120 道练习与新页测试分开存放，课件引用可以打开到物理页。课件第 12 讲物理第 44 页另列“2–4 人为一个小组”，课程提交按教师安排执行。 [课程作业原页](http://127.0.0.1:8768/api/documents/a33df56e28974ed9baf201c0/file#page=44)

首次安装按 [安装文档](INSTALLATION.md) 执行 `scripts/setup.ps1`。本轮在 `tmp/bc_clean_env` 独立环境验证了锁定依赖、核心导入、接口启动与新增契约测试。模型文件、原始课件和索引不是 pip 依赖，需要保留在项目规定目录；首次包下载需要网络。

## 八分钟展示

| 时间 | 展示内容 | 要说明的结论 |
| --- | --- | --- |
| 0:00–1:00 | B+C 统一题目与 LightRAG 正式论文 | Findings of EMNLP 2025；复现和工程围绕同一证据问题 |
| 1:00–2:00 | 四域 16 题及复现设置 | 官方检索被复用，模型、语料与打包适配有明确差异 |
| 2:00–4:00 | 研究概览→B+C 联合审核 | 80 题强弱基线、两组消融；区分代理指标与语义正确性 |
| 4:00–5:00 | 27 题跨课件对照及误判反例 | 检索命中、引用齐全、语义完整不能互相替代 |
| 5:00–7:00 | 全课问答→来源；图谱第 10 讲→关系→PDF 25；冻结公式题→PDF 27 | 用户可回到课件原图核对；覆盖范围明确 |
| 7:00–8:00 | 个人思考与下一阶段规划 | 强基线、分层错误分析、来源隔离和删证据试验 |

真实浏览器已验证：马尔科夫链问题得到带来源的回答；另一条 Viterbi/前向算法请求点击“停止等待”后刷新，通过“恢复回答”显示原结果与可点击引用。恢复是工程验收，不意味着该自然语言回答已通过独立语义评分。

## 本轮实验与审计入口

| 入口 | 内容 |
| --- | --- |
| `research/bc_round/audit-pointer.json` | 120 题原文核对、本地语义初审、18 题原图复核 |
| `research/bc_round/packing-pointer.json` | 80 题原有三组结果、两组新增打包消融、冻结旧文件校验 |
| `research/bc_round/reader-pointer.json` | 27 题 × 4 方法；真实课程服务、纯 BGE 与两个分项候选 |
| 读者版本内 `agent-case-review.json` | 助手抽查 3 题、12 份答案的独立理由，不覆盖本地原判分 |
| `research/bc_round/delivery-verification.json` | 来源哈希、请求账本、输出解析与汇总重算 |
| `research/bc_round/acceptance.json` | 本轮工程验收及测试结果 |
| `research/bc_round/browser/` | 原页、恢复、窄屏、最终研究页的浏览器截图 |
| `research/course_confirmation_v2/active.json` | 120 题新页测试与 120 道新增练习的冻结版本 |
| `research/course_confirmation_v2/evaluation-active.json` | 120 题实测结果与原文对齐回放目录 |

所有自主审核均保留 Silver 标签；没有代签人工 Gold。新增消融与读者对照使用已暴露题目，不作为新的独立确认。方法候选没有晋升默认。

## 复跑与生成

以下命令使用已冻结输出断点恢复，运行前确认本地模型服务在 8777，BGE 在 8779；不要在这些实验期间切换模型。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m research.bc_course_audit run
.\.venv\Scripts\python.exe -X utf8 -m research.bc_packing_ablation run
.\.venv\Scripts\python.exe -X utf8 -m research.bc_reader_study run
.\.venv\Scripts\python.exe -X utf8 -m research.verify_bc_delivery
.\.venv\Scripts\python.exe -X utf8 -m research.replay_course_quote_alignment
.\.venv\Scripts\python.exe -X utf8 scripts/verify_review_workspace.py -q
npm --prefix frontend test
npm --prefix frontend run build
npm --prefix frontend run test:bundle
```

图像复核和答案抽查是已经执行的助手审核记录，相关记录脚本用于保存该判断，不能把重新运行记录脚本当成又做了一次新的独立审核。协议或源码修改会生成新研究版本，不覆盖既有记录。

生成主报告需要已有验收记录和完整实验校验：

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/build_bc_report.py
```

PDF 构建还需执行 `pip install -r requirements-report.txt`，并使用 Windows 微软雅黑字体；`requirements.lock.txt` 是应用运行依赖，不包含 ReportLab。改变内容后要重新渲染检查分页。不要将 `.env`、密钥、本地模型巨型权重或临时虚拟环境作为普通源码作业附件。

## 还没有得到的结论

本轮没有取得原论文全量性能复现，也没有证明图谱普遍优于文本。60 道新来源确认、抽取限额/补抽单因素研究及系统性删证据依赖试验属于下一阶段规划。当前的高质量交付重点是：真实可运行项目、诚实的机制复现、受控消融、负面结果与明确后续假设。


## 同预算复核与规则练习

2026-11-09 新增同预算 27 题 × 3 方法、原文行号读者 27 题、六道串联规则的四条件试验、15 题等长补充比较。入口为“答案评测”页面下半部分，机器记录从 `/api/research/course-followup` 读取。全部原始失败和复核错误保留。

题库页的“双来源规则练习”支持 BPE→哈夫曼、字符预测→独热码、BPE→二元历史。输入使用明确字段，可修改频次、树权重、字符片段和词表。计算展示中间量及两处课件原页。每次计算先验证来源文件和索引指纹，模型调用为零。

新增离线复核命令：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m research.verify_course_followup
```

结果指针分别位于 `research/course_reader_fair/active.json`、`research/course_line_reader/active.json`、`research/course_bridge_validation/active.json`、`research/paper_equal_supplement/active.json`。它们使用旧题或已有课程规则做机制诊断。更大范围的自然语言推理效果需要独立测试。

## 全课图谱提交包

最新图谱构建与证据见 [全课程记录](FULL_COURSE_KNOWLEDGE_GRAPH.md)。新机器使用根目录 `SUBMISSION_README.md`，可无模型启动离线审阅。提交包为 `output/submission/NLP课程设计_BC_全课图谱提交包.zip`，含12份原课件、源码、前端、报告和实验记录；模型按固定版本另行安装。
