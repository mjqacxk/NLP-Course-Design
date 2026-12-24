# 可选：完整演示的本地模型

离线图谱审阅不需要模型。完整问答使用以下固定文件，提交包不携带权重：

|用途|固定来源与版本|监听端口|
|---|---|---|
|教学讲解|`research/large_study/secondary_model.json` 中的 Qwen2.5-3B-Instruct Q4_K_M|8780|
|冻结研究与LightRAG|`research/local_runtime.py` 中的 Qwen3-4B Q4_K_M、llama.cpp b12143|8777|
|全课文本检索|`research/completion/local_embedding_spec.json` 中的 BGE-M3 FP16|8779|

运行 `python -m scripts.setup_submission_models` 下载到 `data/local_runtime/`。每个权重都按固定仓库修订、字节数和SHA-256核对。llama.cpp便携Vulkan包来自固定官方发布标签并核对官方资产摘要。需要约5.4GB权重空间，另留下载缓存和运行时空间。

也可以从已验证机器复制整个 `data/local_runtime/`，随后执行同一命令校验现有文件。复制后不要更改模型名称或目录层次。启动使用 `scripts/start_course_demo.ps1`；模型仅监听127.0.0.1，云端推理开关保持关闭。

首次网络下载需要可访问GitHub与Hugging Face。离线审阅路径已包含在 `SUBMISSION_README.md`，可直接展示全课图谱及既有结果。完整模型下载脚本封装既有已使用的固定下载器；本次未重新下载已有权重。
