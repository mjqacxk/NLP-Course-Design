# NLP LAB 本地部署指南

[返回项目首页](README.md) · [下载《算法之美》MP4](https://github.com/mjqacxk/NLP-Course-Design/releases/download/v1.0/NLP-LAB.mp4) · [查看问答示例](data/acceptance/full-course-graph/course-e2e.json)

本指南面向 **Windows 完整课程包**（包含授课课件 PDF、本地数据库、索引和已构建前端）。如果只需要看宣传片、浏览知识图谱或阅读实验数据，直接按 [README](README.md) 操作即可。

## 1. 离线浏览模式（无需大模型）

推荐 Python 3.13。在项目根目录打开 PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_submission_review.ps1 -Port 8768
```

启动后访问 <http://127.0.0.1:8768/#graph>（端口冲突可改为 `-Port 8769`）。

首次运行会自动校验包内文件并把课件路径指向当前目录。离线模式下可正常浏览 12 讲课件原页、全课知识图谱、概念路径、多格式导出、题库、双来源规则实验室和已有研究结果，不会触发大模型调用。

## 2. 本地大模型问答模式（可选）

先按 `Ctrl+C` 停止离线服务，再下载本地模型权重（约 5.4 GB，支持 SHA-256 校验，模型清单见 [docs/SUBMISSION_MODELS.md](docs/SUBMISSION_MODELS.md)）：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.prepare_submission
.\.venv\Scripts\python.exe -X utf8 -m scripts.setup_submission_models
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_course_demo.ps1 -Port 8768
```

默认使用本地 BGE-M3 检索 890 页课件，并由 Qwen2.5-3B 生成回答（Qwen3-4B 用于研究对比路径），云端接口默认关闭。参考运行环境为 RTX 4060 Laptop 8 GB。

## 3. 快速上手路线

1. 打开**知识图谱**，切换第 4、9、10、12 讲，搜索 `LSTM` 并点开“缓解梯度消失”等关系查看原页。
2. 使用**路径查询**查看 `RNN` 到 `LSTM` 的语义关联路径。
3. 点击右上角**导出**，下载 JSON / GraphML / CSV / ZIP 图谱包。
4. 打开**研究概览**查看 LightRAG 复现与跨讲检索对照结果；启用本地模型后可在**课程问答**页直接提问并点击页码核对原文。

## 4. 验证与前端构建

```powershell
# 离线回归测试
.\.venv\Scripts\python.exe -m pytest -q

# 服务启动后执行全课图谱 35 项接口检查
.\.venv\Scripts\python.exe -X utf8 -m scripts.verify_full_course_graph --url http://127.0.0.1:8768
```

前端源码在 `frontend/src/`，修改后运行 `npm --prefix frontend ci && npm --prefix frontend run build` 重新打包。更详细的构建说明见 [docs/FULL_COURSE_KNOWLEDGE_GRAPH.md](docs/FULL_COURSE_KNOWLEDGE_GRAPH.md)。
