# NLP课程设计 · 论文复现、课程项目与宣传片

**[观看宣传片《算法之美》MV v2（3 分 15 秒）](media/NLP-LAB.mp4)** · [项目首页](README.md) · [逐文件更新索引](docs/FILE_UPDATES.csv)

- 评阅 PDF 时，第 38–40 页可看分镜，附件面板可保存同一份 720p 成片。若网页显示 404，请登录有权限的账号或使用 PDF 附件。
- 线上复核可查看[六道问答](data/acceptance/full-course-graph/course-e2e.json)、[语义抽查](data/acceptance/full-course-graph/semantic-review.json)和[离线验收](data/acceptance/full-course-graph/live-verification.json)。第 34 页记录 35 项接口与文件检查和 25 项回归测试。
- 以下命令仅适用于含授权课件、数据库和构建产物的完整交付包。仅看视频或查阅 JSON 无需启动服务。

## 新电脑：离线审阅模式

建议 Windows、Python 3.13。解压整个 ZIP 到普通目录，不要在压缩软件内部运行。安装 Python 依赖需要网络；图谱、课件和已保存研究结果的查看不需要模型或云端密钥。前端已构建，无需 Node 或 npm。

在解压后的根目录打开 PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_submission_review.ps1 -Port 8768
```

打开 <http://127.0.0.1:8768/#graph>。首次运行先校验包内全部文件，再把**本地副本**中的课件路径改到解压目录。后续重复启动允许本地会话和指定验收报告更新，源码、课件及索引仍按清单校验；允许更新的文件记录在 `.submission-prepared.json`。端口被占用时改为 `-Port 8769`。

此模式支持全课程图谱、12讲筛选、概念别名、原页引用、关联路径、导出、课件浏览和既有研究结果查看。生成式问答需要下面的本地模型模式；离线审阅启动会明确关闭模型调用。

## 完整本地问答演示

解压包不含约5.4GB模型权重、Python虚拟环境或 node_modules。首次下载按固定版本和SHA-256校验，详见 `docs/SUBMISSION_MODELS.md`：

```powershell
.\.venv\Scripts\python.exe -X utf8 -m scripts.prepare_submission
.\.venv\Scripts\python.exe -X utf8 -m scripts.setup_submission_models
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_course_demo.ps1 -Port 8768
```

先结束同端口的离线审阅服务再运行完整演示。默认问答为全课890页检索与Qwen2.5-3B讲解。Qwen3-4B用于原有研究路径。云端调用关闭；本机测试设备为RTX4060 Laptop 8GB，其他设备的速度和显存需求需相应调整。

## 建议演示顺序

1. 全课程知识图谱总览，切换第4、9、10、12讲。
2. 搜索 `LSTM`，点击“缓解梯度消失”等关系，打开课件原页。
3. 查找 `RNN` 到 `LSTM` 的语义关联路径，说明章节归属线与语义关系分开统计。
4. 下载 JSON、GraphML 或完整图谱ZIP，核对原文证据及SHA-256。
5. 进入研究概览，展示 LightRAG 缩小复现、强基线、打包消融和负面结果；完整模型模式下再演示问答。

## 当前交付口径

12讲全部扫描：891个物理页、890页非空文本；271个规范概念、205条原页审定语义关系、780条课程组织关系。833页命中规范概念，128页提供最终关系证据。原有5页、40页和独立章节图谱进入“研究历史图谱”。

全课扫描表示所有资料进入处理范围，关系抽取侧重课程核心知识。仅按语义边统计仍有108个孤立概念；其章节位置及原文可查看，不使用章节边制造语义连通性。所有关系为助手自主审校，不冒充独立人工Gold准确率。无需完成任何“待审核”项才能运行。

原始课件只用于本课程教学与作业评阅；本包未替第三方资料授予新的传播许可。包内不含个人会话、书签和本地API密钥。原实验结果保持冻结。

## 复核

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/verify_review_workspace.py -q
.\.venv\Scripts\python.exe -X utf8 -m scripts.verify_full_course_graph
.\.venv\Scripts\python.exe -X utf8 -m research.verify_bc_delivery
```

前端源码位于 `frontend/src`，修改后执行 `npm --prefix frontend ci` 和 `npm --prefix frontend run build`。修改包内源码后应重新构建提交包，避免清单仍指向旧版本。详细构建过程见 `docs/FULL_COURSE_KNOWLEDGE_GRAPH.md`。
