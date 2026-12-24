# 论文与实现对应

当前实验可从[四域16题](four_domain_mini/results.json)、[100题本地阅读器确认](reader_confirmation/status.json)和[课程问答验证](../data/acceptance/course-reader-upgrade/extension-deepseek/results.json)分别回放。论文正式发表于 [Findings of EMNLP 2025](https://aclanthology.org/2025.findings-emnlp.568/)。下表保留最初模块联调时的测试范围。

所有官方路径均基于 v1.5.7 固定提交。可通过 `rg -n` 对函数名定位，避免不同发布版本的行号漂移。

|论文机制|官方实现|课程项目接口|验证与边界|
|---|---|---|---|
|§3.1 分块|`lightrag/chunker/`、`LightRAG.ainsert`|`backend/chunking.py` → `ainsert_custom_chunks`|固定基线与页结构扩展分开；自定义分块不是论文原始严格配置|
|实体/关系识别|`operate.extract_entities`、`prompt.py` 抽取模板|官方 custom-chunk 入库内部调用|Mock 验证输出解析，真实抽取质量待测|
|描述/Profiling|抽取提示、`_handle_entity_relation_summary`、合并逻辑|保留官方描述与合并|没有重写一个伪图谱算法|
|去重与合并|`operate.merge_nodes_and_edges`|按官方逻辑合并共享实体关系|多文档、删一留一测试|
|图与向量联合索引|`kg/networkx_impl.py`、`kg/nano_vector_db_impl.py`、KV|`data/indexes/<index_id>/`|持久化及重启读取测试|
|低层实体检索|`operate.kg_query`、`_get_node_data`、`_build_query_context`|`QueryParam(mode='local')`|返回实体、关系、chunk 的 Mock 契约验证|
|高层关系检索|`operate.kg_query`、`_get_edge_data`|`QueryParam(mode='global')`|同上，真实关键词质量待测|
|双层融合|`_build_query_context` 等融合路径|`QueryParam(mode='hybrid')`|官方算法分支，没有标签替换|
|普通文本检索|`operate.naive_query`|`QueryParam(mode='naive')`|仅 chunk，Mock 测试确认实体数组为空|
|当前工程 Mix|`kg_query` + `chunks_vdb` 文本召回|`QueryParam(mode='mix')`|作为工程模式，独立于论文方法说明|
|§3.3 生成|`aquery_llm`、官方 RAG prompt|`backend/models.py` 模型接口、SSE|HTTP 适配与前端已实现；真实 LLM 未验收|
|新增增量|`ainsert_custom_chunks` 操作 journal 和恢复|`RAGService.index`|重复、失败、重试、重启均用临时索引测试|
|工程删除|`adelete_by_doc_id`|`RAGService.archive`|共享实体保留，原始文件不删除|
|来源追踪（工程扩展）|custom chunk ID + `aquery_llm.data.chunks`|SQLite `chunk_sources` → PDF 页|已修复官方清理文本造成的 ID 不一致|

课程离线词项搜索走 SQLite FTS5，不在此表中冒充 Naive RAG；它的离线验收单独记录。

