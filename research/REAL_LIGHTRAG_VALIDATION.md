# 第三阶段真实 LightRAG 验证

工程验证记录；真实调用需明确授权。Mock 契约测试不作为真实模型实验结果。

生成日期：2026-10-31 01:06:20 UTC+08:00；原始请求事件使用 UTC。

离线测试 68 项通过、2 项真实 API 测试跳过；上阶段 44 项中保持通过 44 项。[E-TEST]

|Gate|验收项|当前状态|
|---|---|---|
|G1|DeepSeek API 连通|通过|
|G2|真实实体关系抽取|通过|
|G3|官方 LightRAG 真实图谱|通过|
|G4|持久化与重载|通过|
|G5|图谱模式真实证据|通过|
|G6|Local / Global / Hybrid / Mix|通过|
|G7|生成答案与来源映射|通过|
|G8|真实图谱 Web 问答|通过|
|G9|真实模型用量与费用|通过|
|G10|原有功能与数据保护|通过|

G8 已通过浏览器真实 Mix 提问、节点详情及引用打开原页验证，截图位于 docs/screenshots/real-*.jpg。G7 的自动检查核对来源身份、页码和证据链；另对 5 个 Mix 回答进行了代理审阅，完整逐题人工审核仍待进行。

## 模型、版本与范围

模型计划：DeepSeek `deepseek-flash`，非思考模式；SiliconFlow `BAAI/bge-m3`，1024 维。官方 core v1.5.7 的关键源码 SHA256 和本项目源码 SHA256 见 plan.json。[E-PLAN]
计划 ID：`6e273870910702a5`；索引 ID：`b54fc668377a3885`。5 个物理页、5 个 Chunk，25 组问题与模式组合。

真实构建、实体/关系示例、模式命中、延迟、用量均由 runs/<plan_hash>/ 下的原始结果生成；尚未运行的字段不填写数值。

## 当前调用

本阶段 DeepSeek 55 次，BGE-M3 57 次。[E-USAGE]
当前缺少本地 DeepSeek 密钥或匹配预算授权时，不生成真实图谱，不启动其余课件抽取。

## 原有数据保护

```json
{
  "checked_at": "2026-10-30T16:58:35.842589+00:00",
  "documents": 12,
  "source_hashes_match": 12,
  "ocr": {
    "total": 891,
    "chars": 215216,
    "nonempty": 890
  },
  "ocr_counts_unchanged": true,
  "semantic_files_unchanged": true,
  "semantic_index": {
    "state": "ready",
    "id": "aabeb353eadd95ea",
    "pages": 8,
    "chunks": 8,
    "dimension": 1024
  },
  "previous_embedding_attempts": 12,
  "previous_embedding_attempts_unchanged": true,
  "stage3_embedding_attempts": 57,
  "stage3_llm_attempts": 55,
  "llm_key_present": true,
  "llm_calls_enabled": true,
  "kg_embedding_calls_enabled": true,
  "production_graph_index_rows": 2,
  "credential_scan_files": 95,
  "credential_exposure_matches": []
}
```

## 证据索引

- E-BASE：research/deepseek/baseline.json；执行前目录、PDF 哈希、OCR 计数和语义文件哈希。
- E-PLAN：research/deepseek/plan.json；范围、预算、实际安装源码哈希及待批准调用计划。
- E-AUTH：research/deepseek/user_authorization.json、price_recheck_20261031.json；用户对计划的实际批准记录及执行前核价。plan.json 保留批准前的原始计划，授权状态以批准记录为准。
- E-TEST：research/deepseek/offline-tests.xml；默认网络禁用的测试结果。
- E-USAGE：data/llm_usage.sqlite、data/embedding_usage.sqlite；不同预算 ID 的持久化记录。
- E-WEB：research/deepseek/web_validation.json、web_qa_result.json；真实 Web 操作、原始生成回答与实际来源。
- E-QA：runs/<plan_hash>/qa_agent_review.json、quality_review.json；代理审阅记录，未冒充人工金标准。
- E-MODE：runs/<plan_hash>/validation-console.log；官方 local/global 图检索与 mix 额外文本向量检索的实际日志。
- 官方协议与价格依据：research/deepseek/official_sources.json，逐条保留 URL、核对日期及支持的命题。

这是自动化工程核验，未记录为人工审稿或完整论文实验；100 道候选题仍待人工审核。

## 报告方法来源

报告采用 scientific-writing 技能的证据区分与来源记录流程；文献元数据经 arXiv 页面核对，人工复核状态明确保留为 pending。
Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. [doi:10.48550/arXiv.2609.00065](https://doi.org/10.48550/arXiv.2609.00065). 页面当前版本 v2。

## 实际模式记录

|问题|模式|实体|关系|文本|延迟秒|状态|
|---|---|---:|---:|---:|---:|---|
|课件将 Transformer 描述为 Self-attention 与哪种网络的组合？|naive|0|0|5|13.253|passed|
|课件将 Transformer 描述为 Self-attention 与哪种网络的组合？|local|10|19|5|16.252|passed|
|课件将 Transformer 描述为 Self-attention 与哪种网络的组合？|global|12|10|5|15.294|passed|
|课件将 Transformer 描述为 Self-attention 与哪种网络的组合？|hybrid|16|22|5|15.372|passed|
|课件将 Transformer 描述为 Self-attention 与哪种网络的组合？|mix|16|22|5|15.092|passed|
|Self-attention 缺少什么信息，课件用什么表示补充它？|naive|0|0|5|11.678|passed|
|Self-attention 缺少什么信息，课件用什么表示补充它？|local|10|22|5|15.092|passed|
|Self-attention 缺少什么信息，课件用什么表示补充它？|global|15|10|5|16.484|passed|
|Self-attention 缺少什么信息，课件用什么表示补充它？|hybrid|19|18|5|15.507|passed|
|Self-attention 缺少什么信息，课件用什么表示补充它？|mix|19|18|5|15.499|passed|
|BERT 使用 Transformer 的哪一部分，预训练任务有哪些？|naive|0|0|5|14.127|passed|
|BERT 使用 Transformer 的哪一部分，预训练任务有哪些？|local|10|23|4|16.205|passed|
|BERT 使用 Transformer 的哪一部分，预训练任务有哪些？|global|14|10|5|16.228|passed|
|BERT 使用 Transformer 的哪一部分，预训练任务有哪些？|hybrid|20|28|5|16.370|passed|
|BERT 使用 Transformer 的哪一部分，预训练任务有哪些？|mix|20|28|5|17.116|passed|
|GPT-1 使用什么结构，其预训练预测目标是什么？|naive|0|0|5|12.182|passed|
|GPT-1 使用什么结构，其预训练预测目标是什么？|local|10|21|3|16.316|passed|
|GPT-1 使用什么结构，其预训练预测目标是什么？|global|14|10|5|16.791|passed|
|GPT-1 使用什么结构，其预训练预测目标是什么？|hybrid|18|26|5|15.847|passed|
|GPT-1 使用什么结构，其预训练预测目标是什么？|mix|18|26|5|14.902|passed|
|根据课件比较 BERT 和 GPT-1 的编码器、解码器及训练目标。|naive|0|0|5|13.232|passed|
|根据课件比较 BERT 和 GPT-1 的编码器、解码器及训练目标。|local|10|19|3|17.390|passed|
|根据课件比较 BERT 和 GPT-1 的编码器、解码器及训练目标。|global|13|10|5|18.237|passed|
|根据课件比较 BERT 和 GPT-1 的编码器、解码器及训练目标。|hybrid|20|22|5|17.710|passed|
|根据课件比较 BERT 和 GPT-1 的编码器、解码器及训练目标。|mix|21|23|5|16.796|passed|

## 模式用量与延迟

|模式|完成题数|平均延迟秒|总输入 token（含 Embedding）|总输出 token|LLM 请求|Embedding 请求|LLM 估算 USD|
|---|---:|---:|---:|---:|---:|---:|---:|
|naive|5|12.894|7172|1489|5|5|0.003117|
|local|5|16.251|16349|1443|10|5|0.005341|
|global|5|16.607|15965|1918|10|5|0.005422|
|hybrid|5|16.161|19063|1601|10|5|0.005874|
|mix|5|15.881|19100|1363|10|5|0.003045|

输入 token 同时包含 LLM 与 BGE-M3 各自 usage，不能当作同一分词器计数；服务商分项总量见 MODEL_USAGE_REPORT.md。候选池只有 5 个 Chunk，多种模式可能检索到全部页面，本次不据此宣称质量提升。

每题完整回答、命中的实体/关系/正文及引用页码保存在对应 retrieval.json；预设来源页命中仅作诊断，不是人工相关性标签。

## 第四阶段获批扩展实测

计划 `2f8f462b73f597ad55a0` 已获明确批准并真实执行。独立40页索引 `88cd4d771166d7de`：40Chunk / 239实体 / 254关系，20批持久化、检查点重启与官方重载完成。新增DeepSeek 35次，输入68540 / 输出19899Token，估算USD0.02633981；新增BGE 156次、21259输入Token，CNY0。原第三阶段用量与索引保留，未借用旧额度。人工语义质量与40页批量问答待人工gold及独立授权；本节仅报告实际构图。完整结果见[第四阶段真实构图报告](../docs/STAGE4_REAL_BUILD_REPORT.md)。
