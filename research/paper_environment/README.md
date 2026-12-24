# 独立研究参照环境

工程 `.venv` 不承担原论文旧版依赖复现。早期源码位于 `research/sources/LightRAG-early`，固定提交见上级 `REPRODUCTION_NOTES.md`。

实际源码审查发现：早期 requirements 未完整钉死版本；核心直接导入 transformers；`reproduce/Step_1.py` 中 WORKING_DIR 使用字面字符串 `../{cls}`，需要作为明确补丁修正后才能按域隔离运行。读取这些代码后，不能仅执行 README 命令便宣称实现原论文结果。

2026-11-05 已下载并校验 UltraDomain 四个领域，按完整 context 去重得到 177 份文档，随附 768 条问答单列归档。已完成 751 个不同问题的无模型文档级 BM25 诊断。数据与原论文高层综合问题分开保存，细节见 [公共基准准备](../../docs/PUBLIC_BENCHMARK_PREPARATION.md)。

旧版 transformers/torch/graspologic 环境尚未安装，精确发表提交和模型快照尚未确认。本轮采用独立离线准备程序，不导入或执行上游出题/评判客户端。后续先补齐独立执行器、问题版本和模型配置，再按新预算开展模型实验；完整旧环境尚未验收。

纸面配置种子存于 `paper_reference.json`，其中没有确认的参数保留 null。它是复现协议记录，不是已执行实验的锁文件。
