# Windows 安装与模型配置

## 当前 B+C 交付版本

当前默认讲解为本地Qwen2.5-3B与BGE-M3，Qwen3-4B保留研究路径：全课问答覆盖890页，全课程知识图谱覆盖12讲、271概念和186语义关系。新提交包优先按根目录 `SUBMISSION_README.md` 安装与审阅。用 `scripts/start_course_demo.ps1` 启动；本轮验收服务使用端口 8768。安装与复跑、实验版本及提交材料以 [B+C 交付指南](BC_DELIVERY_GUIDE.md) 为准。

2026-11-08 已在新建的 `tmp/bc_clean_env`（不继承已有环境包）中安装 `requirements.lock.txt`，完成 `pip check`、核心模块导入与新增契约测试。依赖安装需要网络，模型和课程索引需另行准备或携带；这不是可脱离模型文件的独立安装包。下文“真实 Embedding”“DeepSeek 试点”为历史云端试验记录，不是当前本地演示的启动要求。

## 离线版本

锁文件的复现环境为 Python 3.13.5、Node 24.14.0 / npm 11.9.0，依赖已安装。新机器建议使用同一 Python 3.13 系列，并具备包下载网络。其他 Python 版本需要独立解析兼容依赖，不能直接称为相同环境。首次安装执行：

```powershell
cd 'E:\project\NLP课程设计'
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
powershell -ExecutionPolicy Bypass -File scripts/start.ps1
```

访问 http://127.0.0.1:8765。初始化 OCR 缓存后，课件检索和页面查看无需模型网络。安装依赖阶段仍需要网络，不属于无网络安装包。

开发时一个终端运行 `scripts/start.ps1 -Dev`，另一个终端进入 `frontend` 执行 `npm run dev`；Vite 将 `/api` 代理到 8765。

## 当前真实 Embedding

SiliconFlow `BAAI/bge-m3` 已完成 8 页真实试点，1024 维语义索引独立存放；原文检索仍覆盖全部 891 页。配置、固定分词器下载与诊断命令见 [EMBEDDING_SETUP.md](EMBEDDING_SETUP.md)。Embedding 使用独立的 `EMBEDDING_CALLS_ENABLED` 与 `EMBEDDING_MAX_CALLS`；后者通过 SQLite 在 CLI、Web、测试进程间累计，本次上限 20 次，不随重启重置。

## DeepSeek 与 LightRAG 图谱试点

本机已在明确批准的独立预算内验证 DeepSeek 和 5 页真实图谱，完整配置见 [DEEPSEEK_INTEGRATION.md](DEEPSEEK_INTEGRATION.md)。新机器的 `.env.example` 保持调用关闭；先填写本地 LLM 字段，取得对应范围与预算授权后再启用。不要将密钥提交到 Git：

```dotenv
MODEL_CALLS_ENABLED=true
LLM_BASE_URL=<兼容 chat/completions 的服务地址，包含 /v1（若服务要求）>
LLM_MODEL=<生成模型标识>
LLM_API_KEY=<密钥，本地服务可为空>
EMBEDDING_CALLS_ENABLED=true
MAX_MODEL_CALLS=<本次允许的 HTTP 请求尝试数>
```

本次模型为 deepseek-flash，显式关闭思考，温度为 0，输出最多 4096 token；非流式与 SSE 已通过真实验证。更换参数、模型或源码需要匹配新的试点计划。真实图谱结果见 [REAL_RAG_TEST_RESULTS.md](REAL_RAG_TEST_RESULTS.md)，原 Embedding 记录见 [EMBEDDING_TEST_RESULTS.md](EMBEDDING_TEST_RESULTS.md)。

`MAX_MODEL_CALLS`、输入/输出 token 和金额上限共同持久化在 LLM SQLite 预算账本中，CLI、Web 和重启共享；本阶段 Embedding 使用独立于上一阶段的请求与 token 上限。缺失用量保持 null，未知请求保留预留额度。[本阶段费用与用量](MODEL_USAGE_REPORT.md)。

先对单份文档小规模验证，避免直接对全部图片课件进行大批量付费抽取：

```powershell
.\.venv\Scripts\python.exe scripts/index_courses.py
.\.venv\Scripts\python.exe scripts/index_courses.py --document-id <文档ID> --allow-model-calls
```

图谱抽取的调用量通常超过单纯问答；实际调用量以 `data/telemetry.jsonl` 为准。模型修订后设置新的 `MODEL_REVISION`。更换嵌入名称、地址、维度或分块会自动使用新的索引目录。旧索引不自动重建。

## 故障恢复

- 解析中断：重新运行 `scripts/audit.py` 或点击重新解析，已完成 OCR 页复用缓存。
- 模型索引失败：确认预算和端点后重试同一文档与同一配置，官方 custom-chunk 操作会按相同输入继续恢复。
- 索引含失败、中断或 stale 记录时暂停模型问答，避免部分更新污染答案。
- 原始 PDF 被外部修改：来源接口会拒绝旧哈希，上传新版本建立独立文档。
- 8765 占用：用 `scripts/start.ps1 -Port 8766`；开发代理端口也需同步修改。
- 中文 PowerShell 输出乱码：使用 UTF-8 终端；持久化 JSON/Markdown 均为 UTF-8。

## 获取论文源码

```powershell
powershell -ExecutionPolicy Bypass -File scripts/fetch_sources.ps1
```

工程依赖通过 PyPI 锁定，源码副本只用于核对。研究环境单独说明见 `research/paper_environment/README.md`，未宣称旧版论文实验已执行。

