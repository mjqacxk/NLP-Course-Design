# NLP LAB · 自然语言处理课程设计

[真实问答验收](data/acceptance/full-course-graph/course-e2e.json) · [语义抽查](data/acceptance/full-course-graph/semantic-review.json) · [205 条语义关系版本的离线验收记录](data/acceptance/full-course-graph/live-verification.json)

六道应用案例的 11 条引用均可打开，内容检查有部分遗漏或误解。24 条语义关系按固定规则抽查，均为 AI 辅助复核。详见上方记录。报告与视频通过课程渠道提交。

以下日期记录对应历史版本，当前图谱含 271 个概念、205 条语义关系和 128 个关系证据页。

> 2026-11-13：全课程知识图谱已发布，12讲、271个规范概念、186条原页审定关系。见 [构建与交付记录](docs/FULL_COURSE_KNOWLEDGE_GRAPH.md) 和 [提交包使用说明](SUBMISSION_README.md)。

> 2026-11-13：默认智能问答已改为完整讲解与课件引用，修复“只返回课件摘录”的问题。查看 [问答修复与验证](docs/COURSE_EXPLANATION_FIX.md)。

> 2026-11-13：前端已重构为语言智能研究工作台，新增真实数据总览、全局搜索、网格/列表课件库和分页练习题库，完成桌面、平板与手机检查。查看 [界面重构与验收](docs/UI_REDESIGN_2026-11-13.md)。

> 2026-11-13：生产修复与验收已更新。查看 [逐项修复记录](docs/GAP_REPAIR_COMPLETION_2026-11-13.md) 和 [B+C 主报告](output/pdf/NLP课程设计报告_BC整合版.pdf)。历史实验保留原版本。

围绕 LightRAG 论文复现构建的课程问答与知识图谱平台，支持课件检索、带原页引用的回答、课程题库、实验比较和审核溯源。

**2026-11-09 发布版已结项：审核清单 1,896 / 1,896 项完成处置，未结事项 0。** 图谱保留 338 个有据条目、隔离 389 个问题条目；120 道课程题完成自主 Silver 复核，158 条旧候选结档。详情见 [发布结项记录](docs/RELEASE_COMPLETION.md)。

| 当前资源 | 实际范围 |
| --- | --- |
| 课程资料 | 12 份 PDF，891 个物理页，全部完成文件和渲染检查 |
| 全课检索与问答 | 890 个非空 OCR 页，本地 BGE-M3 检索，按配置使用 DeepSeek Flash 或本地 Qwen2.5-3B 讲解；图谱与冻结研究保留 Qwen3-4B |
| 全课程知识图谱 | 12讲统一入口，271概念 / 205语义关系，890页全量扫描 |
| 研究历史图谱 | 5页、40页和第7/10/12讲旧版本折叠保留 |
| 课程题库 | 240 道练习，支持按问题和课件筛选。首批含 18 道原图复查题 |
| 新页问答测试 | 120 道测试，分为单问、跨 PDF 双问与指定页拒答 |
| B 研究交付 | 论文分析、缩小复现、80 题证据打包消融、27 题跨章节四方法比较 |
| C 项目交付 | 问答、图谱、课件、学习记录、题库、双来源规则练习、评测与审核档案 |

图谱显示原文摘录与来源关联，原始实验索引单独保留。自主审核结果可追溯，不冒充人工 Gold；完成率指发布清单处置完成率。

## 使用入口

本次已启动的服务：[研究工作台](http://127.0.0.1:8768/#home) · [课程问答](http://127.0.0.1:8768/#chat) · [全课图谱](http://127.0.0.1:8768/#graph) · [交付质量](http://127.0.0.1:8768/#baseline) · [课程题库](http://127.0.0.1:8768/#review)。已有旧页面请刷新一次以载入新界面。

当前机器启动命令：

```powershell
cd 'E:\project\NLP课程设计'
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/start_course_demo.ps1 -Port 8768
```

服务仅监听本机。全课讲解按课程问答配置选择模型；本机已配置 DeepSeek Flash，并使用独立的课程授权和额度。离线模式可设置 COURSE_READER_PROVIDER=local。原课件、OCR 缓存和索引保存在项目目录中。新机器安装见 [安装说明](docs/INSTALLATION.md)。

## 提交材料

- [B+C 整合报告](docs/BC_INTEGRATED_REPORT.md) · [PDF 报告](output/pdf/NLP课程设计报告_BC整合版.pdf)
- [提交与答辩指南](docs/BC_DELIVERY_GUIDE.md)
- [当前发布结项记录](docs/RELEASE_COMPLETION.md)
- [论文与实现映射](research/PAPER_IMPLEMENTATION_MAPPING.md)
- [系统架构](docs/ARCHITECTURE.md)
- [历史开发记录](docs/DEVELOPMENT_HISTORY.md)

B+C 报告中的实测结果对应冻结实验版本；本次界面与审核收尾以发布结项记录为准。

## 验证

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts/verify_review_workspace.py -q
.\.venv\Scripts\python.exe -X utf8 -m research.verify_release_review
.\.venv\Scripts\python.exe -X utf8 -m research.verify_bc_delivery
npm --prefix frontend test
npm --prefix frontend run build
npm --prefix frontend run test:bundle
```

自动回归使用临时存储并阻止外部网络连接。发布校验与 B+C 回放不发新的模型请求。日志位于 `research/release_review/`。
