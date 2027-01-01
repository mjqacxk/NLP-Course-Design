# NLP LAB · 面向自然语言处理课程的可溯源问答与知识图谱系统

围绕 12 讲自然语言处理课程材料，本项目将 **科研实证（B）**、**NLP LAB 课程平台实现（C）** 与 **《算法之美》视听宣传片（A）** 整合为同一套可核查工作流：先通过受控对照实验定位有限证据窗口下的检索与引用断点，再将其转化为分问查证、原页溯源与独立知识图谱功能，最后以 3 分 15 秒短片凝练呈现算法原理、系统交互与核心实验结果。

> **隐私与范围说明**：本公开仓库包含完整项目源码、宣传片原片、脱敏后的实验记录与验收脚本；**不包含**个人课程报告文档、API 密钥、个人隐私信息或受版权保护的原始授课课件 PDF。

---

## 一、《算法之美》宣传片下载与观看（3 分 15 秒 · 720p · 11.5 MB）

> **推荐评阅老师直接使用下方“一键直链下载”，浏览器点击即保存，无需登录或查找按钮。**

| 获取方式 | 链接 | 说明 |
| :--- | :--- | :--- |
| **一键直链下载（推荐）** | [**点击直接下载 NLP-LAB.mp4（Release v1.0）**](https://github.com/mjqacxk/NLP-Course-Design/releases/download/v1.0/NLP-LAB.mp4) | 浏览器直接触发下载，稳定快速，保留完整音轨与原时长 |
| **仓库原文件直链** | [点击下载 raw/main/media/NLP-LAB.mp4](https://github.com/mjqacxk/NLP-Course-Design/raw/main/media/NLP-LAB.mp4) | 直接指向 `main` 分支最新视频文件 |
| **GitHub 文件页** | [查看 media/NLP-LAB.mp4](media/NLP-LAB.mp4) | 对应报告第 33 页二维码，进入后点击右上角 **Download raw file** 即可保存 |

![《算法之美》宣传片精选画面](docs/images/mv-preview.jpg)

<details>
<summary><b>展开查看《算法之美》完整时间轴（00:00–03:15）</b></summary>

| 时间段 | 画面内容 | 重点说明 |
| :--- | :--- | :--- |
| `00:00–00:15` | 片头与课程引入 | 从课程讲义过渡至算法可视化动画 |
| `00:15–00:45` | 分词与序列模型 | BPE 字符对频次比较、HMM 状态转移与路径展开 |
| `00:45–01:15` | 词向量与循环网络 | 语义空间邻近与门控记忆流向 |
| `01:15–01:45` | 自注意力与 BERT | 词间注意力弧线、权重矩阵高亮与双向上下文 |
| `01:45–02:20` | NLP LAB 平台实录 | 全课知识图谱、240 题题库与 1,896 条历史审核档案 |
| `02:20–02:45` | 四页证据预算实验 | `02:37` 定格最终结果（`32/70` 对比 `15/70`），此前跳动数字为过渡动画 |
| `02:45–03:15` | 算法回顾与片尾 | 算法机制、系统交互与实证结果的收束 |

</details>

---

## 二、项目总览（B → C → A 有机统一）

| 模块 | 核心内容 | 仓库对应入口 |
| :--- | :--- | :--- |
| **B · 科研实证** | LightRAG 缩小复现与上下文打包消融、真实软件版本更新与逐字段核验、70 道跨讲双问分问检索与四页预算对照、RRF 通道消融与跨数据集（SQuAD 1.1）迁移验证 | [`research/`](research/) · [`research/PAPER_IMPLEMENTATION_MAPPING.md`](research/PAPER_IMPLEMENTATION_MAPPING.md) |
| **C · NLP LAB 平台** | React + TypeScript + FastAPI 全栈系统：12 讲 890 页指纹课件库与原页高亮、FTS5 + BGE-M3 分问查证、带页码引用的本地智能问答、271 概念 / 205 语义关系全课图谱、240 题课程题库、双来源确定性规则实验室与研究评测看板 | [`backend/`](backend/) · [`frontend/src/`](frontend/src/) · [`data/course_graph/`](data/course_graph/) |
| **A · 《算法之美》** | 3 分 15 秒课程宣传片：串联 NLP 核心算法动画、NLP LAB 实机交互与四页证据预算配对实证 | [`media/NLP-LAB.mp4`](media/NLP-LAB.mp4) · [Release v1.0](https://github.com/mjqacxk/NLP-Course-Design/releases/tag/v1.0) |

---

## 三、系统界面与功能预览

### 1. 语言智能研究工作台
汇总 12 讲课件规模（891 物理页 / 890 可检索文本页）、240 道课程题库与 271 个图谱概念，提供问答、图谱、题库与离线研究评测一站式入口。

![NLP LAB 研究工作台](docs/images/ui-workbench.jpg)

### 2. 全课知识图谱与关系原页追溯
覆盖 12 讲 271 个规范概念与 205 条审定语义关系（另有 780 条章节组织关系独立分层，不混淆语义连通性），支持 2D/3D 视图切换、讲次筛选、概念邻域与语义路径查询，以及 JSON / GraphML / CSV / ZIP 多格式导出。

![全课程知识图谱](docs/images/ui-graph.jpg)

### 3. 可溯源课程问答与原文检索
支持“查原文（SQLite FTS5）”“语义检索（BGE-M3）”与“本地智能问答”三种模式，并落地实验验证的跨讲分问查证机制；每条依据卡片绑定讲次、物理页号与原页核对入口。

![课程问答与依据卡片](docs/images/ui-qa.jpg)

### 4. 双来源规则实验室与 240 题题库
将跨讲规则（如第 4 讲 BPE 最高频合并 + 第 8 讲哈夫曼最小权重合并）封装为确定性交互实验台，修改 JSON 输入即可实时查看中间计算量并跳转对应课件页，全程 0 模型调用。

![双来源规则实验室](docs/images/ui-rule-lab.jpg)

### 5. 离线研究评测与审核档案
将 LightRAG 对照实验、跨讲分问评测与 1,896 条历史审核处置清单内嵌至平台，支持师生直接回查实验协议、成败样例与数据指纹。

![研究概览与验证看板](docs/images/ui-research.jpg)

---

## 四、核心实证结果速览（全量数据可复核）

| 实验主题 | 受控比较 | 关键实测结果 | 原始数据入口 |
| :--- | :--- | :--- | :--- |
| LightRAG 四域盲评 | 朴素向量 vs. LightRAG 混合（32 题，3,000 token） | 4B/3B 两种本地评委一致判决朴素偏好率分别为 `83.3%`（20/24）与 `85.7%`（18/21），未见混合优势 | [`research/four_domain_mini/results.json`](research/four_domain_mini/results.json) |
| 上下文打包消融 | 图谱优先 vs. 原文优先（80 道事实题） | 有据命中由 `29/80`（36.3%）升至 `69/80`（86.3%），与朴素文本 `68/80` 基本持平；新增 40 题中 28 题在两组均载入目标块时发生 | [`research/bc_round/packing-pointer.json`](research/bc_round/packing-pointer.json) |
| 版本变更与字段核验 | 24 对软件版本 120 题 + 14 项目逐字段核验 | 局部更新与全量重建排序一致；引入逐字段核验后无据题拒答由 `1/12` 提至 `12/12` | [`research/versioned_materials/`](research/versioned_materials/) |
| 跨讲双问四页检索 | 整题换序 vs. 分问独立检索（70 题，等预算 2×BGE-M3） | 指定双页命中由 `15/70`（21.4%）升至 `32/70`（45.7%），净差 `+24.3 pp`（18 胜 1 负，`p < 10⁻⁴`） | [`research/course_retrieval_robustness/rankings.json`](research/course_retrieval_robustness/rankings.json) |
| 多路 RRF 通道消融 | 仅稠密 vs. 稠密+稀疏 vs. 稠密+稀疏+图谱 | 70 题四页双页命中依次为 `32 → 29 → 21`，说明有限窗口内引入图谱通道会挤占原文位置 | [`research/course_split_confirmation/`](research/course_split_confirmation/) |
| 生成端探索测试 | 整问自由回答 vs. 分问分项回答（27 题探索子集） | 完整引用 `3/27 → 6/27`，双项同时达标 `2/26 → 6/26`（`p = 0.219`，尚不足以确认稳定提升） | [`research/bc_round/reader-pointer.json`](research/bc_round/reader-pointer.json) |
| 应用验收与语义抽检 | 12 讲接口验收 + 6 题问答 + 24 条图谱边抽检 | 35 项接口全通过；5 题返回 11 条可访问引用、1 题越界拒答；24 条关系中 20 条有原页直接依据 | [`data/acceptance/full-course-graph/`](data/acceptance/full-course-graph/) |

---

## 五、快速运行与项目复现

### 环境要求
- **Python 3.13**（推荐 3.13.x，依赖版本锁定在 [`requirements.lock.txt`](requirements.lock.txt)）
- **Node.js 20+ / npm**（用于构建前端界面）
- **Windows PowerShell**（后端与测试同样支持 Linux / macOS）

### 方式 A：直接克隆本仓库运行离线浏览与研究复核（无需模型、无需 API 密钥）

```powershell
# 1. 克隆仓库
git clone https://github.com/mjqacxk/NLP-Course-Design.git
cd NLP-Course-Design

# 2. 创建虚拟环境并安装 Python 依赖
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt

# 3. 安装并构建前端
npm --prefix frontend ci
npm --prefix frontend run build

# 4. 启动离线 Web 服务（不触发任何外部 API 或大模型调用）
$env:COURSE_DEMO_ENABLED = 'false'
$env:MODEL_CALLS_ENABLED = 'false'
$env:EMBEDDING_CALLS_ENABLED = 'false'
$env:KG_EMBEDDING_CALLS_ENABLED = 'false'
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8768
```

启动后在浏览器访问 **<http://127.0.0.1:8768/#graph>**，即可直接体验：
- **全课程知识图谱**：12 讲切换、271 个概念搜索、205 条语义关系与路径查询、多格式图谱导出；
- **240 题课程题库与双来源规则实验室**：题库筛选作答、BPE + 哈夫曼等确定性规则实时计算；
- **研究概览与验收数据看板**：回查全部离线实验汇总、逐题记录与审核清单。

> 说明：因原始授课 PDF 课件受教学版权限制，仓库未附带 `课件/` 原件；因此直接克隆仓库时“打开原课件 PDF 页面截图”与“本地大模型实时生成问答”处于关闭状态。如需接入自有课程 PDF 或启用本地 Qwen / BGE-M3 完整问答，请参考 [`SUBMISSION_README.md`](SUBMISSION_README.md) 与 [`docs/SUBMISSION_MODELS.md`](docs/SUBMISSION_MODELS.md)。

### 方式 B：一键运行离线自动化测试

```powershell
# 运行核心后端与指标离线测试（全程 0 外部模型调用）
.\.venv\Scripts\python.exe -m pytest tests/test_core.py tests/test_metrics.py -q

# 或运行完整离线回归测试套件
.\.venv\Scripts\python.exe -m pytest -q
```

> 若持有含 `data/reproduction_local/` 本地推理回执的完整离线课程包，还可运行 `python -X utf8 -m research.verify_bc_delivery` 核验本地冻结推理账本。

---

## 六、仓库目录结构

```text
NLP-Course-Design/
├── media/
│   └── NLP-LAB.mp4                 # 《算法之美》宣传片 720p 完整版（3分15秒，11.5 MB）
├── backend/                        # FastAPI 后端：检索、分问查证、图谱服务、题库与规则实验台
├── frontend/                       # React + TypeScript + Vite 前端工作台
├── data/
│   ├── course_graph/               # 已发布的 12 讲知识图谱（active.json 与发布快照）
│   └── acceptance/full-course-graph/ # 35 项接口验收、6 题问答实测与 24 条关系抽检记录
├── research/                       # LightRAG 复现、打包消融、版本更新、跨讲检索与统计复核脚本
├── scripts/                        # 一键启动、模型下载校验与接口验收脚本
├── tests/                          # 后端离线回归与契约测试套件
├── docs/                           # 架构说明、模型配置、开发历程与界面截图
├── .env.example                    # 环境变量模板（默认全部关闭外部模型调用）
├── requirements.lock.txt           # Python 锁定依赖
└── SUBMISSION_README.md            # 完整课程包与本地模型部署详细指南
```

---

## 许可与使用边界

- 本仓库仅供自然语言处理课程教学演示、作业评阅与学术复现交流使用。
- 原始课程讲义仅限授权教学范围，本仓库未附带原始课件 PDF，也不对第三方资料授予再分发许可。
- 所有实验与验收记录的固定快照保留在提交 [`4bf00c5`](https://github.com/mjqacxk/NLP-Course-Design/tree/4bf00c5ff15e82b43d5d5ae212711416cf549d76) 与当前 `main` 分支中，可随时对照核验。
