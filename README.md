# NLP LAB · 可溯源问答与知识图谱

NLP LAB 帮你在自然语言处理课件中找答案、查原文、理清概念之间的关系。比如复习 LSTM 时，你可以从回答中的引用打开课件，核对门控结构图，再沿图谱查看它与 RNN 的联系。

**[观看《算法之美》MV](media/NLP-LAB.mp4)** · [下载 MP4](https://github.com/mjqacxk/NLP-Course-Design/raw/refs/heads/main/media/NLP-LAB.mp4) · [本地运行指南](SUBMISSION_README.md) · [逐文件更新记录](docs/FILE_UPDATES.csv)

## 从哪里开始

| 你想做什么 | 建议从这里开始 |
|---|---|
| 快速了解项目 | 打开上方视频，跳到 **01:45** 看题库、知识图谱和工作台。无需安装软件。 |
| 看一次真实问答 | 打开[六个问答示例](data/acceptance/full-course-graph/course-e2e.json)，对照问题、模型回答、引用和复核意见。 |
| 用课件复习 | 已有完整课程包时，按[运行指南](SUBMISSION_README.md)打开资料库。浏览原页和图谱无需运行大模型。 |
| 研究检索方法 | 查看[论文与代码对应关系](research/PAPER_IMPLEMENTATION_MAPPING.md)和[逐题检索结果](research/course_retrieval_robustness/rankings.json)。 |

## 试着核对一道题

> BPE 第一轮应该合并哪一对字符？为什么？

在课程问答中提出这个问题，点击回答里的引用，打开第 4 讲第 27 页。页面显示相邻字符对 `e s` 出现了 9 次。再往前翻一页，你会看到 `newest` 出现 6 次，`widest` 出现 3 次，每个词都包含一次 `e s`。

这就是 **6 + 3 = 9** 的由来。一次实测中，模型找到了正确页面，却把 6 和 3 解释成两个字符各自的出现次数。遇到类似情况，可以同时打开相邻页，检查数字的单位、公式的条件和图中的标注。

## 《算法之美》视频导航

视频全长 **3 分 15 秒**，720p，约 12.1 MB。GitHub 若只显示文件详情，请点 **Download raw file** 保存后播放。若页面返回 404，请确认当前账号有仓库访问权限。已有配套 PDF 的读者也可以在桌面阅读器的附件面板中保存 `NLP-LAB.mp4`。

<details>
<summary>展开时间轴，直接找到感兴趣的片段</summary>

| 时间 | 内容 | 可以留意的细节 |
|---|---|---|
| 00:00–00:15 | 片头 | 课件怎样过渡到算法动画 |
| 00:15–00:45 | 分词与序列模型 | BPE 频次比较、隐马尔可夫模型的候选路径 |
| 00:45–01:15 | 词向量与循环网络 | 语义邻近和门控机制 |
| 01:15–01:45 | 自注意力与 BERT | 连线与矩阵中的位置关系 |
| 01:45–02:20 | 题库、图谱与工作台 | 从概念关系返回课件 |
| 02:20–02:45 | 跨讲检索实验 | 02:37 显示最终结果，前面的跳动数字是动画过渡 |
| 02:45–03:15 | 回顾与片尾 | 算法和实际操作的对应关系 |

</details>

## 本地运行

[完整课程包运行指南](SUBMISSION_README.md)提供 Windows 安装步骤、端口设置和模型配置。**直接克隆仓库不会获得原始课件包和模型权重。** 如果只有源码，可以先浏览[前端](frontend/src/)、[后端](backend/)和[系统架构](docs/ARCHITECTURE.md)，也可以直接查看已保存的实验记录。

| 模式 | 可用功能 | 所需资源 |
|---|---|---|
| 离线浏览 | 查课件、打开原页、浏览知识图谱、查看已有实验 | 完整课程包及 Python 依赖 |
| 本地问答 | 在浏览功能上增加语义检索、生成回答和引用 | 完整课程包及[本地模型与运行环境](docs/SUBMISSION_MODELS.md) |

## 实验与数据

课程库覆盖 12 讲、891 个物理页，其中 890 页有可检索文本。知识图谱收录 271 个概念和 205 条语义关系。另有 780 条关系记录概念所属讲次。

**一次问两讲的内容，怎样找齐两处依据？** 在 70 道已标明子问边界的双问中，两种方法都执行两次编码，最多返回四页。整题交换顺序检索找齐了 15 题，分别检索再交替合并找齐了 32 题。这里统计的是两张指定页都被检出的题数。另有 26 对可评分回答，同时满足得分点齐全和指定页引齐的题数从 2 增至 6，证据仍不足以确认稳定改善。

<details>
<summary>查看实验依据、测试范围与版本记录</summary>

| 记录 | 可以核对什么 |
|---|---|
| [检索排名](research/course_retrieval_robustness/rankings.json) | 检查每题两张指定页是否都出现在前四页中。分别检索改善 18 题，退步 1 题。 |
| [回答评价记录入口](research/bc_round/reader-pointer.json) | 定位另一组回答实验。26 个有效配对的事后双侧检验 p = 0.219。 |
| [离线检查](data/acceptance/full-course-graph/live-verification.json) | 35 项接口与文件检查的结果。该轮关闭了生成模型。 |
| [应用问答](data/acceptance/full-course-graph/course-e2e.json) | 5 道题共返回 11 条可访问引用，另 1 道指定页越界的问题触发拒答。 |
| [图谱关系抽查](data/acceptance/full-course-graph/semantic-review.json) | 24 条关系中，20 条有直接依据，1 条需限定架构，3 条只见目录层级。内容复核由 AI 辅助完成，未进行独立人工盲评。 |

[实验与工程版本 4bf00c5](https://github.com/mjqacxk/NLP-Course-Design/tree/4bf00c5ff15e82b43d5d5ae212711416cf549d76)保留了上述测试记录。[开发历程](docs/DEVELOPMENT_HISTORY.md)和[文件索引](docs/FILE_UPDATES.csv)可用于追踪历史变化。索引中的日期是 Git 提交日期。查看单个文件的完整变更可运行 `git log --follow --oneline -- README.md`，将文件名换成目标路径即可。

</details>
