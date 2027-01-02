# NLP LAB

面向自然语言处理课程的学习与检索问答平台：查课件原文、看 12 讲知识图谱、做题复算，并附带 3 分 15 秒课程宣传片《算法之美》和全套 LightRAG 检索对照实验数据。

[**下载《算法之美》MP4（11.5 MB）**](https://github.com/mjqacxk/NLP-Course-Design/releases/download/v1.0/NLP-LAB.mp4) · [在线查看视频文件](media/NLP-LAB.mp4) · [本地运行](#本地运行) · [实验数据](#关键实验结论)

---

## 《算法之美》宣传片

全长 **3 分 15 秒**（720p，11.5 MB，带音轨），依次展示 BPE、HMM、词向量、自注意力等课程算法动画、NLP LAB 实际操作录屏以及四页跨讲检索对照结果。

- **直接下载（推荐）**：[**NLP-LAB.mp4（Release v1.0）**](https://github.com/mjqacxk/NLP-Course-Design/releases/download/v1.0/NLP-LAB.mp4) — 点击直接保存，无需登录
- **备用直链**：[raw/main/media/NLP-LAB.mp4](https://github.com/mjqacxk/NLP-Course-Design/raw/main/media/NLP-LAB.mp4)
- **GitHub 文件页**：[media/NLP-LAB.mp4](media/NLP-LAB.mp4)（打开后点右上角 **Download raw file** 也可下载）

![《算法之美》画面预览](docs/images/mv-preview.jpg)

<details>
<summary>时间轴导航（00:00–03:15）</summary>

| 时间 | 内容 | 看点 |
| :--- | :--- | :--- |
| `00:00–00:15` | 片头 | 从课件原图切入算法动画 |
| `00:15–00:45` | 分词与序列模型 | BPE 字符对频次比较、HMM 状态转移与路径展开 |
| `00:45–01:15` | 词向量与循环网络 | 词向量邻近与门控记忆 |
| `01:15–01:45` | 自注意力与 BERT | 注意力连线、矩阵高亮与双向上下文 |
| `01:45–02:20` | NLP LAB 实机演示 | 知识图谱、240 题题库与历史审核记录 |
| `02:20–02:45` | 四页检索实验 | `02:37` 定格最终结果（`32/70` vs `15/70`），前面跳动的数字为过渡动画 |
| `02:45–03:15` | 回顾与片尾 | 算法原理与系统界面的呼应 |

</details>

---

## 界面预览

### 工作台首页
集中展示 12 讲课件（891 个物理页、890 页可检索文本）、240 道练习题与 271 个课程概念，可直接进入问答、图谱、题库和实验看板。

![NLP LAB 工作台](docs/images/ui-workbench.jpg)

### 全课程知识图谱
整理 12 讲共 271 个概念和 205 条语义关系，支持 2D/3D 切换、按讲次筛选、搜索概念邻域、查询概念间语义路径，以及导出 JSON / GraphML / CSV / ZIP。

![全课程知识图谱](docs/images/ui-graph.jpg)

### 课程问答与原文检索
提供全文关键词检索（SQLite FTS5）、BGE-M3 语义检索和本地问答三种模式；回答附带讲次、物理页号与依据摘录，点击即可定位到对应原页核对。

![课程问答与原文依据](docs/images/ui-qa.jpg)

### 双来源规则实验室
把需要跨讲联动计算的规则（例如第 4 讲 BPE 选最高频字符对 + 第 8 讲哈夫曼最小权重合并）做成交互练习：修改 JSON 输入，直接算出中间值和结果并附上对应讲次页码，不调用大模型。

![双来源规则实验室](docs/images/ui-rule-lab.jpg)

### 研究概览面板
将 LightRAG 复现、跨讲分问检索和历史审核清单放进前端页面，方便直接翻看各组实验配置、统计结果和具体错例。

![研究概览面板](docs/images/ui-research.jpg)

---

## 关键实验结论

在开始写平台之前，我们先用本地小模型（Qwen3-4B + BGE-M3）和有限上下文做了几组对照实验，结果直接决定了 NLP LAB 的检索与图谱设计：

- **原文要排在图谱摘要前面**：80 道事实题中，LightRAG 默认先拼图谱摘要时，答对且引对原页只有 `29/80`；把原文块挪到前面后升至 `69/80`（与纯文本检索 `68/80` 基本持平）。
- **版本更新后还要核对“声明主体”**：24 对真实软件版本的 120 题中，局部更新与全量重建排序一致，但原声明被删掉时模型常会错引同页其他依赖；加上逐字段核验后，无据题拒答从 `1/12` 提高到 `12/12`。
- **跨讲双问拆分后检索更稳**：70 道跨讲双问在同等检索次数和 4 页上限下，分别查两个子问再交替合并，两处目标页同时命中的题数从 `15/70` 提升到 `32/70`（18 胜 1 负）。
- **图谱更适合独立浏览，不宜直接混入 4 页文本排序**：在 70 题上用 RRF 把图谱通道并入文本排序后，双页命中反而从 `29/70` 降到 `21/70`（概览页容易挤掉具体事实页），因此平台把知识图谱和分问查证拆成两个独立入口。

<details>
<summary>查看完整实验指标与原始数据文件</summary>

| 实验 | 对照设置 | 主要结果 | 数据入口 |
| :--- | :--- | :--- | :--- |
| LightRAG 四域盲评 | 朴素向量 vs. LightRAG 混合（32 题，3,000 token） | 4B / 3B 评委一致判决朴素胜率分别为 `83.3%`（20/24）和 `85.7%`（18/21） | [`research/four_domain_mini/results.json`](research/four_domain_mini/results.json) |
| 上下文打包消融 | 图谱优先 vs. 原文优先（80 道事实题） | 有据命中 `29/80 → 69/80`（朴素文本 `68/80`），新增 40 题中 28 题两组均已载入原文 | [`research/bc_round/packing-pointer.json`](research/bc_round/packing-pointer.json) |
| 版本更新与字段核验 | 24 对软件版本 120 题 + 14 项目核验 | 局部更新与全量重建排序一致；逐字段核验无据拒答 `1/12 → 12/12` | [`research/versioned_materials/`](research/versioned_materials/) |
| 跨讲双问四页检索 | 整题换序 vs. 分问检索（70 题，2×BGE-M3） | 双页命中 `15/70 → 32/70`（净差 `+24.3 pp`，`p < 0.001`） | [`research/course_retrieval_robustness/rankings.json`](research/course_retrieval_robustness/rankings.json) |
| RRF 通道消融 | 仅稠密 vs. 稠密+稀疏 vs. 三路含图谱 | 四页双页命中 `32 → 29 → 21` | [`research/course_split_confirmation/`](research/course_split_confirmation/) |
| 生成端探索测试 | 整问回答 vs. 分问分项回答（27 题） | 完整引用 `3/27 → 6/27`，双项同时达标 `2/26 → 6/26`（`p = 0.219`，尚不足以确认稳定提升） | [`research/bc_round/reader-pointer.json`](research/bc_round/reader-pointer.json) |
| 应用实测与关系抽检 | 35 项接口检查 + 6 题问答 + 24 条边抽检 | 35/35 通过；5 题返回 11 条有效引用、1 题越界拒答；20/24 条边有原页直接依据 | [`data/acceptance/full-course-graph/`](data/acceptance/full-course-graph/) |

</details>

---

## 本地运行

需要 **Python 3.13** 和 **Node.js 20+**。默认关闭全部大模型与外部 API 调用，克隆后无需配置密钥即可启动。

```powershell
# 1. 克隆仓库并安装依赖
git clone https://github.com/mjqacxk/NLP-Course-Design.git
cd NLP-Course-Design
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt

# 2. 构建前端
npm --prefix frontend ci
npm --prefix frontend run build

# 3. 启动本地服务
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8768
```

启动后打开 **<http://127.0.0.1:8768/#graph>**：

- **开箱可用**：全课程 12 讲知识图谱浏览/搜索/路径查询/多格式导出、研究概览与历史实验记录，以及上传自己的 PDF/PPTX 做全文检索。
- **需要补充本地资源**：由于原始授课课件受版权限制未随仓库分发，查看原课件页面截图、双来源规则实时校验以及本地大模型实时问答需要配套课件与本地模型，具体步骤见 [`SUBMISSION_README.md`](SUBMISSION_README.md) 和 [`docs/SUBMISSION_MODELS.md`](docs/SUBMISSION_MODELS.md)。

### 运行测试

```powershell
# 后端离线测试
.\.venv\Scripts\python.exe -m pytest -q

# 前端测试
npm --prefix frontend test
```

---

## 目录结构

```text
NLP-Course-Design/
├── media/NLP-LAB.mp4               # 《算法之美》宣传片（720p，3分15秒）
├── backend/                        # FastAPI 后端（检索、图谱、题库、规则实验台）
├── frontend/                       # React + TypeScript + Vite 前端界面
├── data/
│   ├── course_graph/               # 12 讲知识图谱发布数据
│   └── acceptance/full-course-graph/ # 接口检查、问答实测与关系抽检记录
├── research/                       # 论文复现与对照实验脚本及原始结果
├── scripts/                        # 启动、模型下载与接口校验脚本
├── tests/                          # 后端测试套件
├── docs/                           # 架构文档、模型说明与界面预览图
└── SUBMISSION_README.md            # 完整课程包与本地模型运行指南
```

---

## 说明

本项目仅用于自然语言处理课程学习、演示与实验复现。原始授课课件未包含在仓库内；报告中引用的历史快照保留在提交 [`4bf00c5`](https://github.com/mjqacxk/NLP-Course-Design/tree/4bf00c5ff15e82b43d5d5ae212711416cf549d76)。
