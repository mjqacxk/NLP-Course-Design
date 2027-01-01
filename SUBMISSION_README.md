# NLP LAB 本地运行指南

[返回项目首页](README.md) · [下载《算法之美》MP4](https://github.com/mjqacxk/NLP-Course-Design/releases/download/v1.0/NLP-LAB.mp4) · [查看问答示例](data/acceptance/full-course-graph/course-e2e.json)

本指南适用于 **Windows 上的完整课程包**。开始前确认包中有授权课件、数据库、索引、文件清单和已构建的前端。GitHub 的源码 ZIP 不包含全部资源。只看视频或阅读实验记录可跳过安装。

## 1. 安装依赖并离线浏览

推荐 Python 3.13。将完整课程包解压到普通目录，在根目录打开 PowerShell。首次安装依赖需要联网，浏览已有课件、图谱和实验结果无需模型或云端密钥。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_submission_review.ps1 -Port 8768
```

打开 <http://127.0.0.1:8768/#graph>。首次运行先校验包内全部文件，再把**本地副本**中的课件路径改到解压目录。后续重复启动允许本地会话和指定验收报告更新，源码、课件及索引仍按清单校验；允许更新的文件记录在 `.submission-prepared.json`。端口被占用时改为 `-Port 8769`。

此模式支持全课程图谱、12讲筛选、概念别名、原页引用、关联路径、导出、课件浏览和既有研究结果查看。生成式问答需要下面的本地模型模式；离线浏览模式会关闭模型调用。

## 2. 启用本地问答（可选）

先在运行离线服务的终端按 Ctrl+C 释放端口。模型需另行下载，约 5.4 GB。安装脚本按指定版本和 SHA-256 校验文件，详见[模型配置](docs/SUBMISSION_MODELS.md)。

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.prepare_submission
.\.venv\Scripts\python.exe -X utf8 -m scripts.setup_submission_models
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_course_demo.ps1 -Port 8768
```

默认问答为全课890页检索与Qwen2.5-3B讲解。Qwen3-4B用于原有研究路径。云端调用关闭；本机测试设备为RTX4060 Laptop 8GB，其他设备的速度和显存需求需相应调整。

## 3. 第一次使用

1. 打开全课程知识图谱，切换第4、9、10、12讲。
2. 搜索 `LSTM`，点击“缓解梯度消失”等关系，打开课件原页。
3. 查找 `RNN` 到 `LSTM` 的语义关联路径，对比章节归属线和语义关系。
4. 下载 JSON、GraphML 或完整图谱ZIP，核对原文证据及SHA-256。
5. 进入研究概览，展示 LightRAG 缩小复现、强基线、打包消融和负面结果；完整模型模式下再演示问答。

## 数据范围

12讲全部扫描：891个物理页、890页非空文本；271个规范概念、205条原页审定语义关系、780条课程组织关系。833页命中规范概念，128页提供最终关系证据。原有5页、40页和独立章节图谱进入“研究历史图谱”。

全课扫描表示所有资料进入处理范围，关系抽取侧重课程核心知识。仅按语义边统计有 91 个孤立概念；其章节位置及原文可查看，不使用章节边制造语义连通性。可查看[关系抽查记录](data/acceptance/full-course-graph/semantic-review.json)，了解 AI 辅助核对原页的范围。

原始课件仅限授权教学用途；本包未替第三方资料授予新的传播许可。包内不含个人会话、书签和本地API密钥。原实验结果保持冻结。

## 开发与验证

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/verify_review_workspace.py -q
.\.venv\Scripts\python.exe -X utf8 -m scripts.verify_full_course_graph
.\.venv\Scripts\python.exe -X utf8 -m research.verify_bc_delivery
```

前端源码位于 `frontend/src`，修改后执行 `npm --prefix frontend ci` 和 `npm --prefix frontend run build`。修改包内源码后应重新构建提交包，避免清单仍指向旧版本。详细构建过程见 `docs/FULL_COURSE_KNOWLEDGE_GRAPH.md`。
