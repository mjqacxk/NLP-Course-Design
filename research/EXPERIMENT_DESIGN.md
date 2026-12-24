# 实验设计

## 研究问题与对照

|问题|主要对照|必要证据|
|---|---|---|
|RQ1 LightRAG 是否改善课程问答|Naive vs Local/Global/Hybrid/Mix|人工审核问题与答案、相同模型和语料、逐题原始结果|
|RQ2 模式与题型差异|五模式按六题型分层|每层样本数、逐题配对结果及重复运行|
|RQ3 跨章节与多跳|跨章节/多跳子集，文本基线对照|完整多页证据链，独立支持性判定|
|RQ4 解析、分块与抽取|固定 vs 页结构分块；OCR 错误分层|独立索引、人工 OCR 抽检和错误传播记录|
|RQ5 性能与成本|索引成本 + 查询成本|实际模型用量、调用数、延迟、失败重试及价格版本|

## 评测集

`build_dataset.py` 在实际课件 OCR 后生成 100 道候选题：36 事实、24 概念、12 比较、10 跨章节、10 多跳、8 无依据题。题目由本次代理草拟，候选证据由独立的本地词项搜索收集，未调用 LLM 生成答案。

**候选命中不是金标准。** 每道题的 reference_answer、gold_evidence、reviewer、reviewed_at 初始为空。审核人需要对照原 PDF 图片确认可答性、公式和来源页，写出参考答案，选择或补充全部证据。跨章节/多跳的难度标签是候选标签，审核时应改正不符合类型的问题。无依据题必须核查整个资料范围。工具允许拒绝/修改候选题。

启动服务后打开 `/api/review` 或查看 `datasets/REVIEW_TABLE.md`。审核工具在浏览器暂存记录，导出仅 approved 条目到 `reviewed.jsonl`。评测脚本检查审核人、时间、参考答案和逐字 OCR 证据与当前来源是否一致；这保证记录完整性，不能代替审稿人的学术判断。

建议先用独立开发集选检索预算/规则，再冻结测试集与哈希。不能依据测试集结果反复调参后将同一测试分数当无偏估计。当前 100 题只有候选状态，尚未建立最终训练/开发/测试划分或独立金标准。

## 控制与执行

工程配置通过 `.env` 固定，向量模型/地址/维度/语义版本和分块产生独立 index_id。五模式使用同一个完整课件集合、生成模型、Embedding、温度 0、上下文总预算、chunk_top_k 和最大回答长度。Reranker 默认关闭。索引未全部 ready 时拒绝正式评测。

Top-K 对图谱实体/关系与文本 chunk 的语义不同，统一数值不能消除索引形式差异；实际 context 中实体、关系和原文占用也不同。保存实际检索数据与用量，而不是声称五模式成本完全相同。

每次重复将 question-mode 对按固定随机种子打乱，生成缓存关闭。默认三次重复；同一问题的多次运行并非独立样本。报告应先按问题聚合，再用问题级配对 bootstrap 分析差异，而不是把重复行当成独立题扩大样本量。当前脚本输出描述性均值及每个指标的有效样本数，未自动进行显著性检验。

```powershell
# 先完成人工审核、模型配置及全部文档索引
.\.venv\Scripts\python.exe research/run_pipeline.py --dataset research/datasets/reviewed.jsonl --output research/runs/course-v1 --repeats 3
# 上一条只校验计划。得到调用授权和预算后显式运行：
.\.venv\Scripts\python.exe research/run_pipeline.py --dataset research/datasets/reviewed.jsonl --output research/runs/course-v1 --repeats 3 --allow-model-calls
```

结果依次为 manifest.json、raw.jsonl、summary.json、figures、REPORT.md。配置不匹配时拒绝复用目录；相同配置续跑跳过已成功条目，错误尝试仍留在原始记录中。调用次数上限为每进程，续跑前仍需核算剩余总预算。

## 指标定义

检索评价单位固定为“文档哈希 ID + PDF 页”，将检索 chunk 的页范围展开并按出现顺序去重。Recall@K = 命中金标准页 / 金标准页总数；Precision@K = 命中 / K（不足 K 个按剩余位置不相关）；MRR@K 取首个相关页倒数；nDCG@K 使用二元相关性和理想排序。当前词项候选不是完整相关性标注，人工审核也应尽可能补全等价相关页。

Exact Match 使用 NFKC、去标点空白；F1 对中文字符和英文数字词计数。开放式解释题的同义正确答案可能获得低重叠分，因此 EM/F1 不能替代 Answer Accuracy。Faithfulness、Relevancy、引用支持性、无依据回答率需要独立人工判定；未测时保持 null。引用文件/页存在性与“该句被证据支持”是不同指标。

输入/输出 token 采用服务实际返回的 usage，Embedding 也单独记账；缺失 usage 不能靠字符数猜测补齐。成本只有在配置对应价格时估算。记录总延迟、P50/P95、成功与失败尝试数，索引耗时由入库返回。第一次冷启动与缓存热启动应分别报告。

## 单变量消融

A：Naive 文本向量 vs Hybrid 图谱；B：Local/Global/Hybrid；C：固定/页结构分块；D：禁用/启用同一术语映射。每个 C/D 条件新建独立索引并复核同一语料。E：仅在引入并固定具体 Reranker 后进行；本次没有启用。

改进方向暂不根据空实验挑选。术语别名开关只是预留可检验条件，等基线和错误分析后决定是否采用，允许观察到无收益或退化。

