"""Render the single-PDF course report from locally verified evidence."""

import argparse
import os
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as RasterImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, Paragraph, Spacer, Table, TableStyle
from reportlab.pdfgen.canvas import Canvas


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output/pdf/NLP课程设计报告.pdf"
ROUND = ROOT / "research/course_rounds/7111444af1c68e51e92d6fbd"
NUMERIC = ROOT / "research/course_numeric_lab"
WIDTH, HEIGHT = A4
MARGIN = 51
BODY = WIDTH - 2 * MARGIN
NAVY = colors.HexColor("#142940")
TEAL = colors.HexColor("#086768")
INK = colors.HexColor("#22364A")
MUTED = colors.HexColor("#4B6073")
LINE = colors.HexColor("#CFDCE1")
PALE = colors.HexColor("#EDF6F5")
TITLE = "面向 NLP 课程课件的图谱增强检索问答系统"


def style(size, leading, *, bold=False, color=INK):
    return ParagraphStyle(
        "course", fontName="ChineseBold" if bold else "Chinese",
        fontSize=size, leading=leading, textColor=color, wordWrap="CJK",
    )


class Report:
    def __init__(self, args):
        fonts = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
        pdfmetrics.registerFont(TTFont("Chinese", str(fonts / "msyh.ttc")))
        pdfmetrics.registerFont(TTFont("ChineseBold", str(fonts / "msyhbd.ttc")))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        self.canvas = Canvas(str(args.output), pagesize=A4, pageCompression=1)
        self.canvas.setTitle(TITLE)
        self.canvas.setSubject("NLP 课程设计报告")
        self.canvas.setAuthor(args.author)
        self.canvas.setCreator("NLP 课程设计")
        self.y = 0

    def box(self, item, space=9):
        _, height = item.wrap(BODY, self.y)
        self.y -= height
        if self.y < 54:
            raise ValueError(f"Page {self.canvas.getPageNumber()} overflow at y={self.y:.1f}")
        item.drawOn(self.canvas, MARGIN, self.y)
        self.y -= space

    def text(self, value, space=9):
        self.box(Paragraph(escape(value), style(11, 18)), space)

    def small(self, value):
        self.box(Paragraph(escape(value), style(9, 14, color=MUTED)), 7)

    def sub(self, title):
        self.box(Spacer(1, 4), 0)
        self.box(Paragraph(escape(title), style(13, 19, bold=True, color=TEAL)), 6)

    def table(self, rows, fractions):
        cells = [[Paragraph(escape(str(value)), style(
            9.4, 14, bold=(index == 0), color=colors.white if index == 0 else INK,
        )) for value in row] for index, row in enumerate(rows)]
        table = Table(cells, colWidths=[BODY * x for x in fractions])
        table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), TEAL),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, colors.white]),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("LINEBELOW", (0, 1), (-1, -1), .35, LINE),
        ]))
        self.box(table, 9)

    def evidence_flow(self):
        c = self.canvas
        self.y -= 44
        steps = ("课件原页", "检索与回答", "对照与诊断", "试点与回归")
        gap = 17
        cell = (BODY - gap * (len(steps) - 1)) / len(steps)
        for index, label in enumerate(steps):
            x = MARGIN + index * (cell + gap)
            c.setFillColor(PALE)
            c.roundRect(x, self.y, cell, 38, 6, fill=1, stroke=0)
            c.setFillColor(TEAL)
            c.setFont("ChineseBold", 10.5)
            c.drawCentredString(x + cell / 2, self.y + 14, label)
            if index < len(steps) - 1:
                c.setFont("Chinese", 11)
                c.drawCentredString(x + cell + gap / 2, self.y + 14, "→")
        self.y -= 7
        self.small("图 1　系统提供可复核的证据，实验定位错误，再以隔离试点和回归验证改动。")

    def figure(self, path, max_height, caption, *, crop=None):
        source = str(path)
        if crop:
            source = BytesIO()
            with RasterImage.open(path) as original:
                original.crop(crop).save(source, format="PNG")
            source.seek(0)
        picture = Image(source)
        factor = min(BODY / picture.imageWidth, max_height / picture.imageHeight)
        picture.drawWidth = picture.imageWidth * factor
        picture.drawHeight = picture.imageHeight * factor
        self.y -= picture.drawHeight
        if self.y < 65:
            raise ValueError("Figure exceeds page")
        picture.drawOn(self.canvas, (WIDTH - picture.drawWidth) / 2, self.y)
        self.y -= 8
        self.small(caption)

    def start(self, anchor, title, eyebrow):
        c = self.canvas
        c.bookmarkPage(anchor)
        c.addOutlineEntry(title, anchor, level=0)
        c.setFillColor(TEAL)
        c.rect(MARGIN, HEIGHT - 54, 23, 3, fill=1, stroke=0)
        self.y = HEIGHT - 65
        self.box(Paragraph(escape(eyebrow), style(9, 13, bold=True, color=TEAL)), 7)
        self.box(Paragraph(escape(title), style(22, 30, bold=True, color=NAVY)), 14)

    def finish(self):
        c = self.canvas
        c.setStrokeColor(LINE)
        c.line(MARGIN, 43, WIDTH - MARGIN, 43)
        c.setFont("Chinese", 8.5)
        c.setFillColor(MUTED)
        c.drawString(MARGIN, 28, "NLP 课程设计  /  科研与工程")
        c.drawRightString(WIDTH - MARGIN, 28, f"{c.getPageNumber():02d}")
        c.showPage()

    def cover(self, args):
        c = self.canvas
        c.bookmarkPage("cover")
        c.addOutlineEntry("封面", "cover", level=0)
        c.setFillColor(NAVY)
        c.rect(0, HEIGHT - 406, WIDTH, 406, fill=1, stroke=0)
        c.setFillColor(colors.HexColor("#61C8B7"))
        c.rect(MARGIN, HEIGHT - 103, 30, 4, fill=1, stroke=0)
        self.y = HEIGHT - 123
        self.box(Paragraph("自然语言处理课程设计报告", style(13, 22, bold=True, color=colors.white)), 22)
        self.box(Paragraph("面向 NLP 课程课件的<br/>图谱增强检索问答系统", style(29, 43, bold=True, color=colors.white)), 19)
        self.box(Paragraph("LightRAG 缩小复现、课程证据问答与数值校验", style(13, 22, color=colors.HexColor("#D2EEEC"))))
        self.y = HEIGHT - 449
        for label, value in (
            ("姓　　名", args.author), ("学　　号", args.student_id), ("班　　级", args.class_name),
            ("指导教师", args.teacher), ("提交日期", args.date),
        ):
            self.box(Paragraph(escape(f"{label}　　{value or '____________________________'}"), style(12, 21)), 11)
        self.y -= 24
        self.small("关键词  检索增强生成、LightRAG、课件溯源、本地推理、数值校验")
        self.finish()

    def contents(self, pages):
        self.sub("目录")
        for number, (anchor, title, _) in enumerate(pages, 3):
            label = f'{number:02d}　{title}'
            self.box(Paragraph(f'<link href="#{anchor}">{escape(label)}</link>', style(10, 15, color=TEAL)), 5)

    def ref(self, text, url):
        self.box(Paragraph(
            escape(text) + f' <link href="{url}" color="#086768">来源</link>', style(9.5, 15),
        ), 8)


def build(args):
    report = Report(args)
    r = report
    sections = [
        ("goals", "1　任务与设计思路", "研究问题与工程目标"),
        ("architecture", "2　系统架构与数据边界", "同一份课件证据连接两条主线"),
        ("trace", "3　证据定位与错误追踪", "从检索、回答到课件原页"),
        ("reproduction", "4　LightRAG 机制的缩小复现", "公开语料、官方检索与成对评判"),
        ("course", "5　课程题集与检索对照", "全课文本与同范围图谱分别检验"),
        ("diagnosis", "6　跨课件实验与失败分析", "从找齐资料到回答完整"),
        ("numeric", "7　数值差值校验与独立复验", "固定原文、共用模型响应"),
        ("transfer", "8　课程迁移与工程取舍", "独立三页试点及可回归的修复"),
        ("acceptance", "9　系统验收与性能", "接口、自动化与浏览器分开记录"),
        ("conclusion", "10　结论与适用范围", "实验结果如何影响系统实现"),
        ("appendix", "附录　复核索引与参考文献", "版本、命令与公开来源"),
    ]

    def begin(key):
        r.start(*next(section for section in sections if section[0] == key))

    r.cover(args)
    r.start("abstract", "摘要与目录", "课程设计概述")
    r.text("本项目将自然语言处理课件转化为可检索、可问答、可逐页核对的学习系统，并以相同的 PDF 物理页映射支撑受控研究。系统收录 12 份 PDF、891 个物理页，其中 890 页有可索引正文。全课文本问答覆盖这 890 页，官方 LightRAG 图谱问答使用 40 页独立快照，包含 239 个实体和 254 条关系。")
    r.text("研究包括四域 16 题的缩小复现、全课 120 道自主 Silver 题的构建及分批评测、以及固定原文条件下的数值读者改进。在 17 道同范围课程诊断题中，BGE 找齐 16 题的参考页，LightRAG Hybrid 找齐 14 题。跨课件拆分在 11 道新页题中提高了证据命中，答案必要得分点完整数却下降，因此保留为实验候选。公开 DROP 的两批独立百分比差值题中，数值校验相对格式基线分别由 80/120 提至 89/120、81/120 提至 88/120。组件随后接入独立三页课程试点，课程迁移仍以诊断和事后回放为证据。")
    r.contents(sections)
    r.finish()

    begin("goals")
    r.sub("1.1 任务")
    r.text("课件检索返回页片段，学生还需要解释、跨页关联及可信来源。本项目以自然语言问题为输入，输出能定位原 PDF 物理页的答案。学习路径包括原文检索、语义检索、文本问答和图谱浏览。证据不足时，系统可以提示缺少的资料。")
    r.sub("1.2 研究问题与工程验收")
    r.table([
        ("问题", "实验设计", "工程对应"),
        ("图谱双层检索能否在本地复现", "以官方 LightRAG 的 naive 与 hybrid 对照，保留四域与换序成对评判。", "支持五种检索模式，显示图谱覆盖范围并提供关系来源。"),
        ("图谱或改进检索是否提高课程问答质量", "固定语料、生成模型与证据预算，分开统计命中、引用和得分点。", "候选须同时看答案与引用表现。实验中未达到要求的策略留在研究入口。"),
        ("怎样减少小模型的差值计算错误", "固定原文与同一模型响应，对照格式基线与确定性校验。", "提供隔离的数值问答，显示原回答、算式、核验结果和操作数原页。"),
    ], [.24, .38, .38])
    r.small("表 1　研究问题、对照方法与系统验收的对应关系。")
    r.sub("1.3 实现分工")
    r.text("图谱抽取、索引及双层检索使用官方 LightRAG [1]。项目实现课程 PDF 与 OCR 的物理页映射、文本检索和证据打包、来源查看器、本地问答恢复、课件与评测版本管理，以及候选方法的对照、回放与数值校验。BGE-M3 [2] 提供文本向量，Qwen3 [3] 生成自然语言答案。")
    r.text("研究和应用共用来源标识。研究分支在冻结索引上验证方法，应用分支读取已经验收的索引，并将课件原页作为可操作的引用。将实验候选接入独立试点，能保留稳定的全课使用路径并检查迁移表现。")
    r.evidence_flow()
    r.finish()

    begin("architecture")
    r.table([
        ("层", "组件和数据流", "边界或保护"),
        ("资料层", "PDF → 逐页解析与 OCR → 原文、页图和物理页标识", "保留原 PDF。可读公式补注绑定 PDF 哈希，与 OCR 分别保存。"),
        ("索引层", "SQLite FTS5、BGE-M3 文本向量、LightRAG 实体关系与原文块", "文本与图谱采用不同范围和独立版本。研究固定输入快照。"),
        ("服务层", "FastAPI → 检索 → 证据预算 → 本地 Qwen → 证据 ID 映射", "问答任务持久化，按请求 ID 恢复。未获支持的页码不应作为引用。"),
        ("交互层", "React 学习界面 → 答案、图谱、原页与学习记录", "同一来源查看器服务学习问答、图谱和冻结题证据。"),
        ("研究层", "冻结题集 → 方法对照 → 原始输出 → 复算和回归", "分开记录课程诊断、公开独立结果和事后回放。"),
    ], [.15, .43, .42])
    r.small("表 2　系统模块和相应的数据边界。")
    r.sub("2.1 语料与运行范围")
    r.text("12 份 PDF 共 891 个物理页。导论第二份课件的物理第 18 页为无可索引正文的照片，文本索引覆盖其余 890 页。主图谱使用 8 份课件中的 40 页、40 个块，包含 239 个实体和 254 条关系。第 7、10、12 讲有独立图谱预览，其页面覆盖与主问答分开显示。")
    r.sub("2.2 图谱模式")
    r.text("naive 直接检索文本向量。local 从实体和局部关联取得证据，global 从关系及主题检索，hybrid 合并这两层结果，mix 加入文本检索结果。各模式使用同一底层来源映射，返回内容由当前图谱和原文块决定。")
    r.sub("2.3 模型与边界")
    r.text("当前本地运行采用 Qwen3-4B Q4_K_M、BGE-M3 FP16（1024 维）和 llama.cpp b12143。主图谱实体关系沿用历史真实抽取，本地版重新计算向量。独立章节与数值试点另行构建。报告中的本地实验未调用付费 API，历史构图调用与本地实验分别统计。")
    r.finish()

    begin("trace")
    r.sub("3.1 物理页是共同的复核单位")
    r.text("参考答案的得分点与运行时引用都能回到课件和物理页。原文搜索 Back-off 在当前服务命中《Language Model》物理第 36 页。打开原页可以核对公式与图形。位置编码的原图核对补注与 OCR 独立存储，避免低质量 OCR 直接成为实验参考答案。")
    r.figure(ROUND / "browser-equation.jpg", 360,
             "图 2　历史实际浏览器记录。手机尺寸打开 Transformer 课件物理第 33 页，原图和逐图核对的公式补注同时可见。")
    r.sub("3.2 相同机制用于纠正评测标签")
    r.text("RNN 课件物理第 27 页的一道损失计算题在 OCR 中缺少 1/T。核对原图后，参考答案由求和 10 修正为平均 2.5，并重新运行受影响的 53 题检索基线。保留修订前版本和结果，11 道跨课件题的题面与证据记录未变。")
    r.finish()

    begin("reproduction")
    r.text("采用论文的四域结构 [1, 4]。每域固定抽取两份文档，每份取两个相邻原文块。抽样与构图协议先于方法答案与评分冻结。每域 4 题，共 16 题，生成 32 份答案和 32 次换序评判。")
    r.table([
        ("维度", "论文设置", "本地缩小设置"),
        ("数据和题量", "UltraDomain 四域，每域 125 道综合问题。", "同四域原文快照，每域 4 个块、4 道本地生成题。"),
        ("图谱与比较", "1,200 token 分块、一次补抽，多条 RAG 基线。", "同分块大小，100 token 重叠，单轮限额抽取。对照官方 naive 与 hybrid。"),
        ("生成与评分", "GPT-4o-mini，四维度换序成对比较。", "Qwen3-4B 与 BGE-M3。同域同源块与生成提示，证据上限 3,000 token。"),
    ], [.18, .40, .42])
    r.small("表 3　论文与本地缩小实验设置。")
    r.table([
        ("领域", "题数", "朴素向量胜", "Hybrid 胜", "换序分歧"),
        ("农业", 4, 4, 0, 0), ("计算机科学", 4, 2, 1, 1), ("法律", 4, 2, 1, 1),
        ("混合", 4, 2, 0, 2), ("合计", 16, 10, 2, 4),
    ], [.27, .13, .20, .20, .20])
    r.small("表 4　总体质量偏好。交换答案位置后两次选择一致才计胜，另有 0 道一致平局。")
    r.text("八次低层与高层探针均返回实体、关系和原文。四域实验重算了覆盖全面性、多样性、帮助性、总体质量，并核验 153 条成功本地回执。在相同证据预算下，16 份 naive 答案均有原文块引用，hybrid 为 5 份。这里统计引用身份，语义支持另行评价。")
    r.text("结果展示了官方机制在四域本地配置下可运行。其总体偏好与原论文的全量对照在抽样、模型、基线数量和评判条件上不同。")
    r.finish()

    begin("course")
    r.text("当前冻结 120 道自主 Silver，包括定义 23、原理 25、比较 27、跨课件 27、数值与公式 18。新加入的 53 题覆盖 12 份课件的 55 个物理页，其中 51 题至少有一个证据页邻接旧证据页。17 道图谱诊断题和 24 道缺证据控制题单列。课程人工 Gold 为 0。")
    r.text("检索主指标为前 5 页是否包含全部标注参考页。平均参考页召回为先逐题计算命中参考页比例，再取平均。另行统计进入提示的证据页、回答引用页和必要得分点。有效替代来源可能未包含在标注中。")
    r.table([
        ("方法", "53 道新页题找齐参考页", "平均参考页召回"),
        ("BM25", "24/53", "57.55%"), ("BGE-M3", "33/53", "70.75%"), ("RRF", "27/53", "62.26%"),
    ], [.30, .40, .30])
    r.small("表 5　统一使用全课 890 页冻结索引。题库总规模与各次运行题量分别报告。")
    r.table([
        ("方法", "40 页内打包找齐参考页", "回答引用全部参考页"),
        ("BM25", "15/17", "12/17"), ("BGE-M3", "16/17", "14/17"),
        ("官方 LightRAG Hybrid", "14/17", "13/17"),
    ], [.35, .33, .32])
    r.small("表 6　同一 40 页内的 17 道诊断题，共 51 份回答。共享块、生成模型、提示和最多 4 页／2,800 token 的证据预算。")
    r.text("前一阶段另有 56 题文本对照，共 168 份答案。必要词项与引用页同时命中为 BM25 34/56、BGE 33/56、RRF 32/56。RRF 相对 BGE 的按课件聚类配对 95% 区间为 −17.07 至 +10.17 个百分点。词项与页码是代理指标，语义正确性仍需复核。")
    r.text("两组同范围结果支持把文本检索保留为强基线，把图谱作为可溯源的探索入口。图谱浏览价值与图谱问答得分分别判断。")
    r.finish()

    begin("diagnosis")
    r.text("跨课件候选只输入题干，由本地模型生成两条搜索子查询。保留原问题 BGE 检索的首位结果，再交替引入两条子查询的结果，总预算仍为 5 页。开发组完整命中由 BGE 的 2/16 增至 4/16，之后用 11 道新页题复查。")
    r.table([
        ("方法", "打包找齐参考页", "引用全部参考页", "同模型评分必要点齐全"),
        ("BGE", "2/11", "1/11", "9/11"), ("RRF", "2/11", "1/11", "7/11"),
        ("两子查询 BGE", "4/11", "2/11", "7/11"),
    ], [.28, .23, .23, .26])
    r.small("表 7　11 道新页跨课件题、33 份答案。Qwen3-4B、提示和 2,800 token 证据预算一致。得分点为匿名同模型复核。")
    r.sub("6.1 逐题反例与工程动作")
    r.text("北大语料标注与地名切分题需要《Introduction to NLP》物理第 42 页和《Word Analysis》物理第 18 页。前者支持分词和词性标注，后者支持单字行政区标记与地名合并。拆分检索找齐两页，答案却只引用地名规范页，并漏答“市”与地名合并。")
    r.text("新题集入口保留两个证据按钮和每个得分点的原文摘录。可分别检查缺页、漏引与漏答。考虑到必要点齐全数下降，拆分候选仍保留在实验记录。")
    r.sub("6.2 删页与缺证据")
    r.text("六道桥接候选在平铺输出格式下只有 2/6 能答对两部分且引用对应片段。删去任一参考页后，12 次均未得到两处正确引用，模型仍在 12 个缺证据字段中尝试回答。此前 24 道专门的缺证据控制题均触发拒答。这两种控制对应不同任务难度，结果分别解释。")
    r.finish()

    begin("numeric")
    r.text("数值差值校验沿用程序辅助推理的计算分工思路 [6]。Qwen 先回答并提供算式。校验器从引用原文提取字面量、单位和位置，要求算式操作数能绑定原文且单位兼容，才执行确定性计算。绑定不成立时保留原输出与状态。")
    r.text("使用人工标注的 DROP 段落 [5]，每段只取一题，开发与新验证按段落标识和内容哈希隔离。两批主验证均为百分比差值题，使用固定原文、同一 Qwen 响应及官方评分。四次长度截断作为共同错误保留在分母。")
    r.table([
        ("指标", "第一批（120）", "第二批（120）", "混合回归（100）"),
        ("格式归一化基线", "80", "81", "68"),
        ("保守校验版", "89", "88", "70"),
        ("净变化（百分点）", "+7.50", "+5.83", "+2.00"),
        ("配对 95% 区间", "+2.50 至 +13.33", "+1.67 至 +10.00", "0 至 +5.00"),
        ("精确 McNemar p", "0.01172", "0.01563", "0.50000"),
        ("改对 / 改错", "10 / 1", "7 / 0", "2 / 0"),
        ("激进校验对照", "97", "89", "70"),
    ], [.31, .23, .23, .23])
    r.small("表 8　准确性按官方 Exact Match。混合组用于回归，增益未通过显著性门槛。")
    r.text("两批主验证均达到预设门槛。激进版本在两批百分点题得分更高，保守版增加的单位和多步保护体现范围取舍。冻结统计与后续修复分开记录。逗号小数解析适配后，340 条原始响应回放得到 90/120、89/120、70/100；该组数字属于事后回放。")
    r.text("后处理复用原模型响应，新增模型请求为 0。当前机器测得后处理中位耗时约 0.446 毫秒。该耗时只计处理已有算式，模型生成算式的开销包含在读者推理中。")
    r.finish()

    begin("transfer")
    r.text("研究组件接入独立三页课程试点。来源为导论第 1 讲物理第 4 页、HMM 物理第 4 页、Transformer 物理第 62 页。试点构图得到 26 个实体、26 条关系，并在重载后通过两种模式产生 12 份课程诊断答案。")
    r.table([
        ("模式", "原模型", "原数值组件", "概率适配后回放", "引用参考页"),
        ("naive", "3/6", "3/6", "5/6", "6/6"), ("mix", "3/6", "3/6", "5/6", "6/6"),
    ], [.17, .17, .22, .23, .21])
    r.small("表 9　两种模式使用同六题。四题来自同一页，概率适配在看过这组错误后制定。")
    r.text("HMM 样例中，模型把 0.85 与 0.95 的差写为 −0.10。课程适配器用实际引用页中的 85% 和 95% 核对，输出 10 个百分点。它只处理原页能明确绑定的单步差值。BERT 样例把第二个 50% 写成 0%，原文不支持该操作数，校验器未覆盖此类读取错误。")
    r.figure(NUMERIC / "browser-mobile.jpg", 235,
             "图 3　历史实际浏览器记录的局部。手机尺寸可比较模型原答、核验答案、算式和原页入口。",
             crop=(13, 433, 347, 803))
    r.text("公开题的独立收益支持把校验放入可选试点，课程回放用于验证错误修复。课程全量默认问答继续使用原配置，试点结果不并入主问答的准确率。")
    r.finish()

    begin("acceptance")
    r.table([
        ("本轮核验", "实测结果"),
        ("当前服务与证据链", "本地启用 890 页文本索引和 40 页图谱。冻结题接口分别返回新版 120 题与历史 103 题。跨课件反例两张原页均返回 HTTP 200，条件请求返回 304。"),
        ("离线自动化", f"后端 {args.backend_tests}，前端 5 项通过且生产构建成功。新增用例覆盖未发布状态、冻结读取和哈希拒绝。"),
        ("研究复算", "核验课程扩充包 24 个文件、18 张原图、12 份课件与 180 个受保护文件。复算 DROP 340 题、四域 16 题与 153 条成功回执。"),
        ("实际浏览器", "历史点击覆盖公式原图、历史记录与收藏、章节选择，以及三页数值试点。当前工作环境关闭浏览器操作，新题入口、章节关系和断线恢复没有新增实际点击记录。"),
    ], [.24, .76])
    r.small("表 10　验收按执行方式分别记账。")
    r.sub("9.1 性能与异常恢复")
    r.table([
        ("串行 HTTP 负载", "P50", "P95"),
        ("无答案缓存首反馈，60 次", "0.318 s", "2.103 s"),
        ("无答案缓存完整返回，60 次", "3.992 s", "7.411 s"),
        ("同题缓存首反馈，优化前 → 后", "0.026 → 0.021 s", "0.457 → 0.026 s"),
        ("同题缓存完整返回，优化前 → 后", "0.083 → 0.091 s", "0.504 → 0.564 s"),
        ("PDF 同页复用，每组 118 张", "0.132 → 0.019 s", "0.172 → 0.025 s"),
    ], [.52, .24, .24])
    r.small("表 11　历史真实 HTTP 验收。首反馈提早，完整缓存答复 P95 略升。数据来自本机串行负载。")
    r.text("真实 HTTP 断开后后台任务仍完成，按原请求 ID 取回答案。停用本地 Qwen 的演练中，原文搜索可用，新请求报告失败，已完成答案仍可重放。旧私有备份已在本机隔离目录恢复。当前未进行新机器的完整冷启动验收。")
    r.finish()

    begin("conclusion")
    r.table([
        ("观察", "工程决策", "证据边界"),
        ("同范围 17 题中 BGE 找齐更多参考页", "保留全课文本问答，图谱以关系与来源浏览补充。", "课程 Silver 小样本。"),
        ("两子查询增加完整证据，必要得分点下降", "保留研究候选，展示逐题证据和未答全的原因。", "跨课件 11 题且同模型复核。"),
        ("固定原文的差值校验两次获得正增益", "接入独立数值试点，呈现算式及操作数来源。", "公开 DROP 子任务。三页课程回放用于诊断。"),
        ("公式核对修复了参考标签，后续能重跑", "题集与答案共用原页查看器，最新与历史冻结版分别展示。", "本轮验证接口、构建及数据哈希。"),
    ], [.31, .39, .30])
    r.small("表 12　实验结果对应的系统决策及可推广范围。")
    r.sub("10.1 交付范围")
    r.text("工程侧完成本地课程检索、可溯源问答、图谱浏览、学习记录与恢复。科研侧完成官方机制的四域缩小复现、课程迁移与强文本基线对照、以及数值读者组件的独立验证。版本和来源映射使同一故障可以沿题目、检索、提示、回答与 PDF 页逐级定位。")
    r.sub("10.2 局限")
    r.text("四域试验为每域 4 题，模型和基线与原论文有差异。课程 Silver 缺独立人工 Gold，新页题仍与旧证据相邻。引用页正确仅表明来源身份，引用是否支持每条论断仍需独立复核。数值校验可检查可追溯的操作数与计算，目标属性的识别仍依赖模型理解。")
    r.text("有待验证的研究问题是，在独立课程来源上，证据充分后的逐证据作答能否同时提高引用和必要点完整度。工程复核重点是补齐最新题入口、图谱关系和等待恢复的实际点击，再分开统计首反馈和完整生成的延迟。")
    r.finish()

    begin("appendix")
    r.table([
        ("复核对象", "冻结版本或核验入口"),
        ("全课文本索引 / 主图谱", "12a9c919b0d0004934f0fc30 / f9f7b4e0fcb402c3222b0b20"),
        ("课程 120 题 / 四域缩小实验", "438ccde31bd6845d0510d1b4 / 20347c1eb0b138128003a517"),
        ("DROP 组件 / 课程数值试点", "87c1df000f87d30bb4aa5249 / cda8a6ed616454c071fdb802"),
        ("17 题图谱 / 11 题跨课件回答", "43685452d56da8581b4e4457 / 2caaa027389d11b4c4dba746"),
    ], [.35, .65])
    r.small("表 13　可定位的版本标识。")
    r.small("复核命令在项目本机运行。报告单独阅读时，方法、样本、指标、结果与主要反例见正文。")
    r.small("python -X utf8 -m research.verify_course_extension")
    r.small("python -X utf8 -m research.grounded_difference_safe_verify")
    r.small("python -X utf8 -m research.four_domain_mini verify")
    r.sub("参考文献")
    r.ref("[1] Guo Z, Xia L, Yu Y, et al. LightRAG: Simple and Fast Retrieval-Augmented Generation. Findings of EMNLP, 2025.", "https://aclanthology.org/2025.findings-emnlp.568/")
    r.ref("[2] Chen J, Xiao S, Zhang P, et al. M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation. arXiv:2402.03216, 2024.", "https://arxiv.org/abs/2402.03216")
    r.ref("[3] Yang A, Li A, Yang B, et al. Qwen3 Technical Report. arXiv:2505.09388, 2025.", "https://arxiv.org/abs/2505.09388")
    r.ref("[4] TommyChien. UltraDomain. 数据集发布页。", "https://huggingface.co/datasets/TommyChien/UltraDomain")
    r.ref("[5] Dua D, Wang Y, Dasigi P, et al. DROP: A Reading Comprehension Benchmark Requiring Discrete Reasoning Over Paragraphs. NAACL-HLT, 2019.", "https://aclanthology.org/N19-1246/")
    r.ref("[6] Gao L, Madaan A, Zhou S, et al. PAL: Program-aided Language Models. ICML, 2023.", "https://proceedings.mlr.press/v202/gao23f.html")
    r.sub("本轮源码指纹")
    r.small("以下为工作区实际文件 SHA-256 的前 16 位，供区分本轮验收版本与已有提交基点。")
    for name in ("backend/round_status.py", "frontend/src/CourseRoundProgress.tsx", "tests/test_course_round_services.py"):
        r.small(f"{name}　{sha256((ROOT / name).read_bytes()).hexdigest()[:16]}")
    r.finish()

    if r.canvas.getPageNumber() != len(sections) + 3:
        raise ValueError("Contents and pagination diverged")
    r.canvas.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--author", default="")
    parser.add_argument("--student-id", default="")
    parser.add_argument("--class-name", default="")
    parser.add_argument("--teacher", default="")
    parser.add_argument("--date", default="")
    parser.add_argument("--backend-tests", required=True, help="Verified summary of the final offline run")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    build(parser.parse_args())


if __name__ == "__main__":
    main()
