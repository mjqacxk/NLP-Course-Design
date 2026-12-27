# NLP LAB · 可溯源问答与知识图谱系统

**[观看《算法之美》｜3 分 15 秒 · 720p](media/NLP-LAB.mp4)**　·　[下载 MP4](https://github.com/mjqacxk/NLP-Course-Design/raw/refs/heads/main/media/NLP-LAB.mp4)　·　[查看逐文件更新记录](docs/FILE_UPDATES.csv)

项目地址为 [github.com/mjqacxk/NLP-Course-Design](https://github.com/mjqacxk/NLP-Course-Design)。课程平台提交的 60 页 PDF 是本次评阅稿。仓库 output 目录中的早期报告仅供追溯。

## 给评阅老师的观看说明

1. 点击上方《算法之美》。若页面只显示文件信息，请点击 **Download raw file**，保存后播放。视频约 12.1 MB，无需安装项目或启动模型。
2. 如 GitHub 显示 404，请确认登录了有访问权限的账号。也可直接下载课程平台上的完整 PDF，用支持附件的桌面 PDF 阅读器打开附件面板，将 **NLP-LAB.mp4** 保存后播放。浏览器预览可能隐藏附件。
3. PDF 第 38–40 页保留了 12 张关键帧和分镜分析。网络受限或平台过滤附件时，可按下表对照阅读。

| 时间 | 观察重点 | 可回查的内容 |
|---|---|---|
| 00:00–00:15 | 片头与课件引入 | 从课程材料进入算法演示 |
| 00:15–00:45 | BPE、隐马尔可夫模型 | 对照频次、状态转移和原始课件 |
| 00:45–01:15 | 词向量、循环网络与记忆 | 观察语义邻近和门控示意 |
| 01:15–01:45 | 自注意力和 BERT | 比较位置间权重及双向上下文 |
| 01:45–02:20 | 题库、图谱、工作台与审核 | 271 个概念、1,896 项历史处置记录 |
| 02:20–02:45 | 四页证据预算实验 | 02:32–02:34 为动画过渡，不能作为统计结果，02:37 定格 32/70，对照 15/70，净增 17 题 |
| 02:45–03:15 | 算法画面回顾、工作台与片尾 | 结尾回到答案依据的核对 |

以上为便于定位的近似区间。数字表示四页内同时检出两张指定课件页的题数。报告第 17 页表 8 给出对照和配对检验。原片为《算法之美》MV v2，片长 195 秒，共 5,850 帧。仓库与 PDF 使用同一份完整时长的 720p 副本。

## 报告与项目怎样对应

学生查阅模型回答时，怎样知道哪一页支持哪一句？我从复现 LightRAG 开始，把候选检索、证据入模、引用输出和答案评价分开记录，再把原页核对功能做进课程系统。MV 用算法动画、实机界面与原始课件串起这条查证路径。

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
| [media/NLP-LAB.mp4](media/NLP-LAB.mp4) | 以《算法之美》MV v2 替换旧片。与 PDF 附件逐字节一致的 3 分 15 秒版本，1280 × 720，H.264 视频和 AAC 音频。 |
| [docs/FILE_UPDATES.csv](docs/FILE_UPDATES.csv) | 同步全仓路径索引。下载后按路径、状态、最近提交或说明筛选。 |
| [.gitattributes](.gitattributes) | 保留发布目录中 GraphML 原始字节，避免 Windows 检出时的换行转换。 |
| [live-verification.json](data/acceptance/full-course-graph/live-verification.json) | 将离线验收更新为 205 条语义关系版本，可核对版本号与逐项结果。 |
| [course-e2e.json](data/acceptance/full-course-graph/course-e2e.json) | 记录六次提问、回答、返回页、模型请求数和复核意见。 |
| [semantic-review.json](data/acceptance/full-course-graph/semantic-review.json) | 记录 24 条关系的标识、方向、原始页键及支持范围，对应 PDF 附录 C。 |

[实验与工程基线 4bf00c5](https://github.com/mjqacxk/NLP-Course-Design/tree/4bf00c5ff15e82b43d5d5ae212711416cf549d76) 固定了报告所用的验收证据。本次替换成片并更新观看指引和文件索引，不改变模型、图谱或实验结果。索引覆盖本次提交中的全部跟踪文件，历史行按 Git 记录最近一次变更，本次更新行以“本次发布”标记。提交日期反映入库时间，不代表实验日期。可用下列命令查看任一文件的具体改动。

```bash
git log --follow --oneline -- README.md
git log -p -- data/acceptance/full-course-graph/live-verification.json
```

## 运行与历史资料

仅观看视频、核对实验记录时无需安装依赖。要运行系统，请阅读[完整交付包说明](SUBMISSION_README.md)。Git 仓库不包含完整本地模型权重或原始课件包，完整演示需要授权课件、对应索引及本地模型。历史记录见[开发历程](docs/DEVELOPMENT_HISTORY.md)和[早期版本说明](https://github.com/mjqacxk/NLP-Course-Design/blob/4bf00c5ff15e82b43d5d5ae212711416cf549d76/README.md)。

视频 SHA-256 为 `d900a5e497faf0a6321111acc6fb730127d6131c5baa09e1354941f09606770c`。
