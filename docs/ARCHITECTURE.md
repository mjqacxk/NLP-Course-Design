# 系统架构

```mermaid
flowchart LR
  UI[React 学习平台] --> API[FastAPI 本机 API]
  API --> C[SQLite 课件与历史目录]
  API --> P[PDF OCR / PPTX 解析]
  P --> S[逐页文本、坐标与来源]
  S --> F[FTS5 原文检索]
  S --> B[固定 / 页结构分块]
  B --> E[独立 BGE-M3 客户端]
  E --> TV[试点文本向量索引]
  TV --> UI
  B --> L[官方 LightRAG]
  L --> V[NanoVectorDB]
  L --> G[NetworkX 图谱]
  L --> M[可配置模型服务]
  L --> X[chunk ID 到课件页映射]
  X --> UI
```

## 数据与索引

本次新增的文本语义检索位于 `backend/embedding.py` 与 `backend/semantic.py`，独立使用 SiliconFlow BGE-M3，不需要 LLM。真实向量位于 `data/semantic_indexes/<Embedding配置哈希>/<范围与分块哈希>/`；清单区分 real/mock、模型地址、修订标识、维度、固定分词器、文本处理与 PDF 来源哈希。生产服务禁止将 Mock 标记为真实索引，模型不一致时拒绝复用。当前只包含 8 页 / 8 片段，不建立实体关系图谱。LLM、Embedding 的密钥与调用开关分别读取。

`documents` 保存文件哈希、路径、状态、别名与原始版本；`pages` 保存文档 ID、实际 PDF 页号、标题和正文；FTS5 保存中英词项。标题来自页内首个有效文本行，是检索提示，尚未构建完整多级章节树。

官方索引使用 JsonKVStorage、NanoVectorDBStorage、NetworkXStorage、JsonDocStatusStorage。`index_documents` 保存课程应用的入库状态，`chunk_sources` 将官方清理后的 chunk ID 映射到课件页范围。所有索引位于 `data/indexes/<配置哈希>/`，清单包含模型地址、名称、语义版本、向量维度、解析器、分块及术语配置。密钥不进入清单。

结构分块以页为边界，尽量保留段落；长段落仍按 token 预算切分。固定基线在连续文档 token 上滑窗，保留跨页范围。这是课程工程分块扩展，不作为论文原始分块实现。原始 OCR 文本始终保存。启用术语规则时附加可追踪的别名，不把别名当作课件原句。

官方 `ainsert_custom_chunks` 负责实体关系抽取、合并、向量化、持久化和可恢复操作。此 API 在官方中已标为 deprecated，因来源可追踪需求使用固定版本封装；升级必须先重跑核心契约测试。

## 生命周期

文件状态为 uploaded → parsing → parsed，或 failed/interrupted。只有独立索引记录达到 ready，文档才对模型检索可用。OCR 逐页检查点可继续使用。原文件内容改变时新建哈希版本，不覆盖旧索引。

重复哈希文件不作为第二知识来源。名称相近或内容相似只进入审计候选，不自动删除章节。移出知识库保留原文件；当前模型索引用官方文档删除接口清理共享实体贡献，其他旧索引版本标记 stale 后禁止问答，直到完成同步。

## API

|接口|用途|
|---|---|
|GET /api/health、/api/stats|本机服务与实际语料状态|
|GET /api/documents|文件与独立索引状态|
|POST /api/documents/upload|校验并上传 PDF/PPTX，异步解析|
|POST /api/documents/{id}/parse、index|重试解析或显式构建模型索引|
|POST /api/documents/{id}/archive|移出知识库并保留原文件|
|GET /api/documents/{id}/pages|逐页 OCR 文本及元数据|
|GET /api/documents/{id}/file|原文件，可用 #page 定位 PDF|
|GET /api/documents/{id}/pages/{page}/image|原始页面渲染图|
|GET /api/search|SQLite 原文词项检索|
|GET /api/models/status|真实 Embedding 检查记录、独立语义索引范围、预算及 LLM / 图谱状态|
|POST /api/semantic/search|BGE-M3 真实文本向量检索，返回余弦分数与 PDF 页码|
|POST /api/chat|SSE：start / evidence / token / done / error|
|GET /api/conversations、/{id}|持久化对话历史|
|GET /api/graph|官方局部子图，最多 300 节点，界面默认 100|
|GET /api/research、/api/review|真实验收状态、候选题审核工具|

模型问答通过官方 `aquery_llm(QueryParam(mode=...))` 同时获得生成流及实际检索上下文。引用卡片代表检索证据，不自动证明生成句子受到证据支持；引用准确率仍须独立评价。多轮历史传给生成模型，当前官方检索不自动改写追问中的指代。

`/api/chat` 的 `retrieval` 显式选择 `source`、`semantic`、`lightrag`：前两项返回原文证据，只有 `lightrag` 使用生成模型与图谱。`EmbeddingClient.official_function()` 提供官方 `lightrag.utils.EmbeddingFunc`。当前独立 5 页图谱已由真实 DeepSeek 抽取并使用 BGE-M3 生成实体、关系和 Chunk 向量；五模式各验证 5 题，真实结果独立记录。

`backend/llm.py` 显式传递非思考参数及关键词 JSON 格式，`backend/budget.py` 持久化请求/token/金额预留；图谱 Embedding 使用另一预算 ID。`backend/pilot.py` 对照页白名单、原文哈希、源码及批准计划。`RAGService.sources()` 仍使用真实 Chunk ID 映射物理页；生成答案的 SOURCE 标记通过本次检索证据校验后显示为页码入口。

上传限制扩展名、文件头、文件大小与文件名路径；随机内部文件名避免覆盖。服务只监听本机，限制 Host 与跨源写请求。JavaScript MIME 显式注册，适配 Windows 注册表造成的 text/plain 映射。需要远程部署时须另行配置身份验证，当前启动脚本不对外监听。

