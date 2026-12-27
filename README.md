# NLP LAB · 可溯源问答与知识图谱系统

**[观看《页码为证》｜90 秒 · 720p](media/NLP-LAB.mp4)**　·　[下载 MP4](https://github.com/mjqacxk/NLP-Course-Design/raw/refs/heads/main/media/NLP-LAB.mp4)　·　[查看逐文件更新记录](docs/FILE_UPDATES.csv)

项目地址为 [github.com/mjqacxk/NLP-Course-Design](https://github.com/mjqacxk/NLP-Course-Design)。课程平台提交的 60 页 PDF 是本次评阅稿。仓库 output 目录中的早期报告仅供追溯。

## 给评阅老师的观看说明

1. 点击上方《页码为证》。若页面只显示文件信息，请点击 **Download raw file**，保存后播放。视频约 3.4 MB，无需安装项目或启动模型。
2. 如 GitHub 显示 404，请确认登录了有访问权限的账号。也可直接下载课程平台上的完整 PDF，用支持附件的桌面 PDF 阅读器打开附件面板，将 **NLP-LAB.mp4** 保存后播放。浏览器预览可能隐藏附件。
3. PDF 第 38–40 页保留了 12 张关键帧和分镜分析。网络受限或平台过滤附件时，可按下表对照阅读。

| 时间 | 观察重点 | 可回查的内容 |
|---|---|---|
| 00:00–00:12 | 从一个问题进入课程库 | 12 讲、891 个物理页 |
| 00:12–00:31 | 从答案点开引用 | 发射概率公式、Transformer 结构图 |
| 00:31–00:42 | 从图谱返回课件 | 第 10 讲第 22 页的查询向量 |
| 00:42–01:06 | 交互计算和换序评判 | 修改权重后重算，检查模型偏好是否随顺序改变 |
| 01:06–01:30 | 两问交替取页与结果回看 | 四页预算下，双页命中由 15/70 提高至 32/70 |

## 报告与项目怎样对应

学生查阅模型回答时，怎样知道哪一页支持哪一句？我从复现 LightRAG 开始，把候选检索、证据入模、引用输出和答案评价分开记录，再把原页核对功能做进课程系统。宣传片展示这条查证路径。

| 赛道与页码 | 内容 | 仓库入口 |
|---|---|---|
| B · 第 6–25 页 | 缩小复现、来源更新、跨讲检索与回答评价 | [论文与实现](research/PAPER_IMPLEMENTATION_MAPPING.md) · [逐题排名](research/course_retrieval_robustness/rankings.json) · [回答记录指针](research/bc_round/reader-pointer.json) |
| C · 第 26–37 页 | 课件检索、问答、原页、知识图谱、练习与审核 | [后端](backend/) · [前端](frontend/) · [图谱版本](data/course_graph/active.json) |
| A · 第 38–40 页 | 宣传片分镜、操作记录和实验数字 | [成片](media/NLP-LAB.mp4) |
| 总结与附录 · 第 41–60 页 | 学习反思、参考文献、复算路径、实机截图、语义抽查 | [系统架构](docs/ARCHITECTURE.md) · [验收记录](data/acceptance/full-course-graph/) |

## 如何复核结论

- **检索**。对每题分别检查两个指定物理页是否都在前四页内。70 题中，分检独有成功 18 题，换序独有成功 1 题。子问边界已给定，结果不代表自动拆问能力。
- **生成**。另一个题集的 26 个有效配对中，模型初评答全且指定页引齐的题数由 2 增至 6，事后双侧检验 p = 0.219。引用页齐全仍需检查对应句子。
- **工程**。图谱有 271 个规范概念、205 条语义关系及 780 条组织关系。离线验收通过 35 项检查，未调用回答模型。另做 6 道应用测试，5 道生成回答的 11 条引用均能取回文件，1 道越界题正确拒答。BPE 例子说明页码正确时仍可能误读计数。
- **语义**。24 条抽查关系中，20 条有原页直接支持，1 条需限定架构，3 条只见目录层级。答题与图谱内容均为 AI 辅助复核，未进行独立人工盲评。

## 本轮与上一轮逐文件更新

| 文件 | 更新及核对方式 |
|---|---|
| [README.md](README.md) | 将观看与下载入口放在首页首屏，补充时间轴、页码、数据解释、版本与访问说明。 |
| [SUBMISSION_README.md](SUBMISSION_README.md) | 区分 PDF 评阅、在线观片和完整离线包运行，保留模型配置与启动步骤。 |
| [media/NLP-LAB.mp4](media/NLP-LAB.mp4) | 新增与 PDF 附件逐字节一致的 90 秒版本，1280 × 720，H.264 视频和 AAC 音频。 |
| [docs/FILE_UPDATES.csv](docs/FILE_UPDATES.csv) | 新增全仓路径索引。下载后按路径、状态、最近提交或说明筛选。 |
| [.gitattributes](.gitattributes) | 保留发布目录中 GraphML 原始字节，避免 Windows 检出时的换行转换。 |
| [live-verification.json](data/acceptance/full-course-graph/live-verification.json) | 将离线验收更新为 205 条语义关系版本，可核对版本号与逐项结果。 |
| [course-e2e.json](data/acceptance/full-course-graph/course-e2e.json) | 记录六次提问、回答、返回页、模型请求数和复核意见。 |
| [semantic-review.json](data/acceptance/full-course-graph/semantic-review.json) | 记录 24 条关系的标识、方向、原始页键及支持范围，对应 PDF 附录 C。 |

[实验与工程基线 4bf00c5](https://github.com/mjqacxk/NLP-Course-Design/tree/4bf00c5ff15e82b43d5d5ae212711416cf549d76) 固定了报告所用的验收证据。本次补充观看入口和文件索引，不改变模型、图谱或实验结果。索引覆盖本次提交中的全部跟踪文件，历史行按 Git 记录最近一次变更，本次更新行以“本次发布”标记。提交日期反映入库时间，不代表实验日期。可用下列命令查看任一文件的具体改动。

```bash
git log --follow --oneline -- README.md
git log -p -- data/acceptance/full-course-graph/live-verification.json
```

## 运行与历史资料

仅观看视频、核对实验记录时无需安装依赖。要运行系统，请阅读[完整交付包说明](SUBMISSION_README.md)。Git 仓库不包含完整本地模型权重或原始课件包，完整演示需要授权课件、对应索引及本地模型。历史记录见[开发历程](docs/DEVELOPMENT_HISTORY.md)和[早期版本说明](https://github.com/mjqacxk/NLP-Course-Design/blob/4bf00c5ff15e82b43d5d5ae212711416cf549d76/README.md)。

视频 SHA-256 为 `a12f46b765997fde5ed3656b3d0a8520dfcc0ef860a432d524973c9cd3ae700b`。
