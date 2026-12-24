"""Build the B+C report only from completed, checked local evidence."""
import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_course_design_report import Report, ROOT, style, HEIGHT, WIDTH, MARGIN, NAVY, colors, Paragraph


def read(path):
    return json.loads(path.read_text('utf-8'))


def new_course_results():
    pointer = ROOT / 'research/course_confirmation_v2/evaluation-active.json'
    if not pointer.exists():
        return None
    record = read(pointer)
    path = ROOT / record['folder'] / 'results.json'
    if sha256(path.read_bytes()).hexdigest() != record['results_sha256']:
        raise ValueError('Course confirmation results changed')
    release = path.parents[2]
    manifest = read(release / 'cohort-manifest.json')
    results = read(path)
    if read(path.parent / 'protocol.json')['spec']['cohort'] != manifest['sha256']:
        raise ValueError('Course confirmation result and cohort differ')
    supplement_path = release / 'practice-supplement-manifest.json'
    if supplement_path.exists():
        supplement = read(supplement_path)
        if (supplement['cohort_sha256'] != manifest['sha256']
                or sha256((release / 'practice-supplement.json').read_bytes()).hexdigest() != supplement['sha256']):
            raise ValueError('Practice supplement and cohort differ')
        manifest['counts']['practice'] += supplement['n']
    return record['folder'], manifest, results


def followup_result(name):
    pointer = ROOT / 'research' / name / 'active.json'
    if not pointer.exists():
        return None
    record = read(pointer)
    path = ROOT / record['folder'] / 'results.json'
    if sha256(path.read_bytes()).hexdigest() != record['results_sha256']:
        raise ValueError('Follow-up result changed: ' + name)
    return path.parent, read(path)


class ReviewReport(Report):
    def __init__(self, args):
        super().__init__(args)
        self.md = ['# 面向 NLP 课程的可溯源问答系统', '',
                   'LightRAG 复现、证据组织改进与评估 · B+C 整合报告', '']

    def cover(self, args):
        c = self.canvas
        c.setTitle('面向 NLP 课程的可溯源问答系统：LightRAG 复现、证据组织改进与评估')
        c.bookmarkPage('cover')
        c.addOutlineEntry('封面', 'cover', level=0)
        c.setFillColor(NAVY)
        c.rect(0, HEIGHT - 406, WIDTH, 406, fill=1, stroke=0)
        self.y = HEIGHT - 123
        self.box(Paragraph('自然语言处理课程设计 · B 研究＋C 项目', style(13,22,bold=True,color=colors.white)),22)
        self.box(Paragraph('面向 NLP 课程的<br/>可溯源问答系统',style(29,43,bold=True,color=colors.white)),19)
        self.box(Paragraph('LightRAG 复现、证据组织改进与评估',style(14,23,color=colors.white)))
        self.y = HEIGHT - 449
        for label, value in [('姓名',args.author),('学号',args.student_id),('班级',args.class_name),('指导教师',args.teacher),('提交日期',args.date)]:
            if value:
                self.box(Paragraph(f'{label}　　{value}',style(12,21)),11)
        self.small('项目成果：论文机制复现、课程问答平台、证据组织消融与可追溯审核')
        self.small('发布说明：2026 年 11 月更新；原始实验按冻结版本保留')
        self.small('关键词　检索增强生成、图谱、上下文预算、课程溯源、受控实验')
        self.finish()

    def start(self, anchor, title, eyebrow):
        super().start(anchor, title, eyebrow)
        self.md += ['## ' + title, '', eyebrow, '']

    def text(self, value, space=9):
        super().text(value, space)
        self.md += [value, '']

    def small(self, value):
        super().small(value)
        self.md += [value, '']

    def sub(self, title):
        super().sub(title)
        self.md += ['### ' + title, '']

    def table(self, rows, fractions):
        super().table(rows, fractions)
        self.md += ['| ' + ' | '.join(map(str, rows[0])) + ' |',
                    '| ' + ' | '.join(['---'] * len(rows[0])) + ' |']
        self.md += ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows[1:]] + ['']

    def ref(self, text, url):
        super().ref(text, url)
        self.md += [f'[{text}]({url})', '']


def build(args):
    folders = {k: ROOT / read(ROOT / f'research/bc_round/{k}-pointer.json')['folder']
               for k in ('audit', 'packing', 'reader')}
    data = {k: read(v / 'verification.json') for k, v in folders.items()}
    audit, packing, reader = [data[k] for k in ('audit', 'packing', 'reader')]
    assert audit['reviewed'] == 120
    assert all(n == 80 for n in packing['completed'].values())
    assert all(n == 27 for n in reader['completed'].values())
    acceptance = read(ROOT / 'research/bc_round/acceptance.json')
    visual = read(folders['audit'] / 'agent-visual-review.json')
    r = ReviewReport(args)
    r.cover(args)
    r.start('abstract', '摘要与阅读导航', '研究问题：有限上下文中怎样组织可靠证据')
    r.text('本课程设计同时完成 B 研究与 C 项目两条主线。研究选取 Findings of EMNLP 2025 的 LightRAG，在本地小模型上完成四域缩小复现，再围绕图谱与原文的上下文分配开展受控消融。工程以 12 份 NLP 课件为知识源，提供全文与语义检索、带原页引用的课程问答、知识图谱浏览和实验结果核查。')
    r.text('核心发现是：证据检索、上下文装入、回答完整度和引用支持是四个不同环节。80 题中，原文优先将当前图谱优先适配层的“短语命中且引用参考原文”由 29/80 提高到 69/80，但普通文本检索已达 68/80。较大的改善首先说明适配层可以修复，尚未证明图谱优于强文本基线。新增两组打包消融和四组课程读者实验进一步检查了这个解释。')
    r.text('课程练习题库共 240 题。首批 120 题完成原文、指纹与自主语义复核，其中 18 道查看了公式与表格原图。新增 120 题覆盖 12 讲，另设 120 题新页测试。旧 27 道跨课件对照保留为诊断材料。')
    r.small('版本说明：历史实验与研究版验收保留原记录；2026-11-13的生产修复、全课程图谱及最新验收见第9.6–9.9节。')
    r.table([('阅读目标', '对应章节'), ('B：论文、复现与机制分析', '第 1–5 节'), ('C：课程项目、审核与验收', '第 6–9 节'), ('自己的思考、计划与答辩', '第 10–11 节'), ('复现入口与参考文献', '附录')], [.48, .52])
    r.finish()

    r.start('task', '1　任务对齐与贡献边界', '一套问题、两条成果线')
    r.text('作业 B 要求复现近两年 NLP 顶会相关论文，并写出自己的思考和规划；C 要求围绕课程构建 NLP 项目。统一选题为“面向 NLP 课程的可溯源问答系统：LightRAG 复现、证据组织改进与评估”。LightRAG 的正式记录为 Findings of EMNLP 2025，保留 Findings 标识，按 2026 年提交时间满足近两年的年份范围。')
    r.table([('层次', '本项目实际完成'), ('官方方法复用', 'LightRAG 的图谱抽取、实体关系索引与双层检索；BGE-M3 向量；Qwen3 本地推理。'), ('研究实现', '冻结输入、统一上下文与输出预算、AB/BA 换序评判、逐题结果、证据打包消融、来源聚类区间及请求账本。'), ('工程实现', '课件 OCR 与物理页映射、多范围检索问答、来源查看器、图谱原页跳转、后台问答恢复、研究结果可视化。'), ('原创思考', '区分图谱检索能力与适配层打包效果；把覆盖、完整、引用和语义支持分层评测，并据此决定是否发布候选。')], [.24, .76])
    r.sub('研究问题与假设')
    r.text('RQ1：缩小的本地图谱能否复现双层检索流程及论文观察？RQ2：在同一批候选证据下，原文优先的改善来自更多原文，还是图谱本身的补充？RQ3：跨课件检索命中提升后，分项回答能否同时改善答案完整和引用支持？这三个问题逐层连接检索、组织和回答。')
    r.text('本轮以可检查的实验和运行材料满足研究与项目要求。没有教师细化评分表，因此不把自拟验收条件写成教师评分标准；质量判断以证据是否足够支持具体结论为准。')
    r.finish()

    r.start('paper', '2　LightRAG 机制与复现设置', '先分清论文方法与实验适配')
    r.text('LightRAG 将文档中的实体与关系构造成图，并为文本、实体及关系建立可检索表示。低层检索围绕具体实体，高层检索围绕关系和主题；Hybrid 组合两层信息。相关原文用于支撑答案。图结构能增加连接信息，但抽取错误、关系稀疏或上下文预算竞争都可能抵消收益。[1]')
    r.table([('要素', '本地实际设置及其影响'), ('语料与问题', '四域各 2 文档、每文档 2 个相邻 1200-token 块；每域 4 题，总 16 题。属于缩小复现，非论文全量表格。'), ('构图', '每块至多 5 实体、5 关系，无补抽；限制成本，也可能损失桥接关系。'), ('模型', 'Qwen3-4B Q4_K_M / llama.cpp Vulkan；BGE-M3 FP16。生成和评判使用同一小模型。'), ('官方检索', '调用 aquery_data；top_k=6，chunk_top_k=2；实体和关系各 650 token，上限 4400，关闭重排。'), ('项目适配', 'pack_evidence 以实体→关系→原文装入 3000 token，再由统一 Prompt 生成。该顺序是项目适配，不等于官方回答链。'), ('评判', 'Naive/Hybrid 共 32 份答案，AB 与 BA 两次换序；分歧保留，避免只取有利顺序。')], [.2, .8])
    r.text('这套复现保留了图谱抽取、双层索引、官方检索与四域比较的机制；语料规模、模型、抽取限额、问题和生成适配均有差异。论文的质量与效率结论不能直接移植到本配置。')
    r.finish()

    r.start('replication', '3　缩小复现与诊断起点', '负面结果如何转化为可检验的问题')
    r.table([('指标', '实际结果'), ('答案生成', '16 题 × 2 方法，32 份答案'), ('换序一致偏好 Naive', '10 题'), ('换序一致偏好 Hybrid', '2 题'), ('AB/BA 不一致', '4 题')], [.56, .44])
    r.text('在此配置中，小模型评判更偏好 Naive。只含少量原文块的语料使向量检索较容易直接命中，而抽取限额可能降低图谱覆盖；这两点是待分离的解释，不是已证明的原因。')
    r.sub('从调用链识别更直接的机制')
    r.text('检查项目适配层发现，图谱记录先进入上下文，原文在预算剩余时才被装入。即使官方检索返回了正确原文，生成器也可能看不到它。这提示可以固定检索结果，仅改变证据装入顺序，从而避免同时改变检索和阅读器。')
    r.text('后续 80 题来自四域 16 个新增来源文档，以短事实与原文锚点为主。这个实验适合检查“有无把正确原文送入模型”，并不代表论文综合性长答案评价。原文优先的候选在该实验前已经确定；本轮额外两组消融使用已暴露题目，因此明确标为事后机制诊断。')
    r.sub('控制与审计')
    r.text('保留原三组答案和冻结检索结果，不覆盖历史输出。本轮两组新方法共生成 160 份答案，统一 3000-token 上下文上限、128-token 输出上限；按问题与方法哈希安排顺序。请求消息、原始响应、逐题得分、代码指纹和旧文件哈希均保存。')
    r.evidence_flow()
    r.finish()

    r.start('packing', '4　80 题证据组织消融', '直接控制上下文，区别弱对照与强基线')
    labels = {'naive': '普通文本检索', 'hybrid': '图谱优先', 'original_first': '原文优先＋图谱', 'original_only': '仅保留原文', 'reserved_2000': '原文 2000＋图谱'}
    r.table([('方法', '短语命中', '短语＋引用', '证据入上下文')] + [(labels[m], f"{v['answer_match']}/80", f"{v['grounded_answer']}/80", f"{v['gold_in_context']}/80") for m, v in packing['totals'].items()], [.34, .22, .22, .22])
    r.text('“短语＋引用”要求答案命中参考短语且引用对应原文 ID。它是可复算的合取代理指标；只验证引用身份，不等于逐句语义蕴含。所有计数以完整 80 题为分母，失败不从分母剔除。')
    r.text('原文优先相对图谱优先为 40 胜、40 平、0 负，净增 50 个百分点；相对普通文本检索仅 4 胜、73 平、3 负，净增 1.25 个百分点。前者是修复当前适配的证据，后者不足以宣称图谱明显领先。')
    frozen_cases = read(ROOT / 'data/reproduction_local/course_effect_studies/7671c9fa9b1af82857fe65e8/case_results.json')
    groups = []
    for domain, title in [('agriculture', '农业'), ('cs', '计算机'), ('legal', '法律'), ('mix', '混合')]:
        cases = [row for row in frozen_cases if row['domain'] == domain]
        assert len(cases) == 20 and len({row['document_id'] for row in cases}) == 4
        groups.append((title, *[f"{sum(r['scores'][m]['grounded_answer'] for r in cases)}/20"
                               for m in ('naive', 'hybrid', 'original_first')]))
    r.table([('领域', '普通文本', '图谱优先', '原文优先')] + groups, [.25, .25, .25, .25])
    r.sub('新增消融的作用')
    r.text('仅原文：保留 Hybrid 返回的原文候选，移除实体与关系。原文 2000＋图谱：先在 2000 token 内放入完整原文块，再用图谱填满总预算。这些方法固定检索候选，主要检查图谱补充与原文预算分配。整块装入可能造成预算剩余，不能将预算上限理解为每题实际长度相同。')
    for key in ('original_only_minus_original_first', 'reserved_2000_minus_original_first'):
        c = packing['comparisons'][key]
        name = '仅原文－原文优先加图谱' if key.startswith('original_only') else '原文 2000－原文优先加图谱'
        w = c['win_tie_loss']
        r.small(f"{name}：差值 {100*c['delta']:+.2f} 个百分点；来源文档聚类 95% 区间 [{100*c['ci95'][0]:.2f}, {100*c['ci95'][1]:.2f}]；{w.get('win',0)} 胜、{w.get('tie',0)} 平、{w.get('loss',0)} 负。")
    r.finish()

    r.start('interpretation', '5　机制解释与结论强度', '避免把指标改善误写成算法普遍优势')
    only = packing['totals']['original_only']['grounded_answer']
    reserve = packing['totals']['reserved_2000']['grounded_answer']
    r.text(f'本轮仅原文为 {only}/80，原文优先加图谱为 69/80；限制原文预算后为 {reserve}/80。比较这些数值时，必须同时查看“参考原文是否进入上下文”。来源缺失属于打包或检索错误；来源已在上下文而回答失败属于读者或生成错误。')
    r.table([('观察', '支持的推断', '下一步如何反驳'), ('原文优先大幅修复图谱优先', '上下文装入策略是本配置的重要瓶颈。', '在新来源上固定候选与预算复测；若改善消失，缩小结论范围。'), ('相对 Naive 只净多 1 题', '简单事实题中强文本基线已较好。', '冻结确需多来源的题，避免把单文档事实当作图推理。'), ('仅原文与加图谱的差异', '可估计现有图谱记录的边际作用。', '增加逐句支持与关系正确性审核，区别有用连接与冗余描述。'), ('限制原文预算的表现', '预算与整块选择共同影响来源保留。', '固定实际长度，再比较压缩原文、句级选择和原块装入。')], [.28, .34, .38])
    r.text('本项目没有用这些探索性区间进行方法选择后的显著性宣称。题目按来源聚类，能减少把同文档多题当作完全独立样本的问题，但只有 16 个来源，且新消融在旧题上运行，区间仍应作为诊断性不确定度。')
    r.text('研究验收时的系统决策：全课默认使用文本问答；LightRAG以明确的40页范围提供图谱探索和可选问答。原文优先作为研究配置保留。后续新增的12讲统一课程图谱见第9.7–9.9节，与这组冻结LightRAG对照分别计数。')
    r.finish()

    r.start('dataset', '6　120 道课程题自主审核', '来源真实、问法自然、公式回到原图')
    r.table([('题型', '题数'), ('定义 / 原理 / 比较', '23 / 25 / 27'), ('跨课件 / 数值与公式', '27 / 18'), ('原文与文件指纹核对', f"120 题；异常 {len(audit['literal_failure_ids'])}；内部单元编号泄漏 {len(audit['internal_id_questions'])}"), ('本地模型语义初审', f"{audit['reviewed']}/120；{audit['verdicts']}"), ('独立原图查看', f"{visual['questions']} 道；逐题理由与图片 SHA-256 已记录")], [.43, .57])
    r.text('审核分为三个层次。程序核对每个得分点引文能否在真实索引正文中定位，并比对来源正文和 PDF 指纹。本地模型检查参考答案的主体、条件、方向、单位和多来源需求。助手另外逐张查看公式、代码和表格原图，避免 OCR 顺序错误被当作正确参考。')
    r.text('例如，RNN 序列损失原式包含 1/T，因此四步损失 1、2、3、4 的平均值为 2.5；LSTM 忽略偏置的参数量按 4d(d+m)，d=8、m=4 时为 384；硬币指定观测序列的似然不额外乘组合系数。这些条件已写进题目或参考，避免改变题意。')
    r.text('审核标签为自主 Silver，人工 Gold 为否。本地生成与本地评判使用同一模型，助手视觉复核也不等同于教师独立人工标注。新增 53 题多数来源靠近旧题页面，不能因为是“新增题”就视为来源完全独立。')
    r.text('首批 120 题用于调试、演示、回归和错误分析。更严格的后续确认应按来源文档或章节隔离，并在开启确认集前冻结参数、提示和评分方法。')
    r.finish()

    r.start('reader', '7　27 道跨课件读者实验', '把真实服务纳入比较，而不只评价纯检索器')
    r.text('四种方法共用冻结来源和题目，最多 4 页、2800-token 证据预算与 1024-token 输出上限。真实服务直接执行 CourseAnswerService.query，包括其稀有英文锚点处理；纯 BGE 作为独立对照。分项读者要求两个部分分别携带有效引用，某部分无有效引用时仅拒答该部分。拆分检索复用既有问题拆分与向量。')
    labels2 = {'bge': '纯 BGE', 'production': '真实课程服务', 'facet_current': '当前检索＋分项', 'facet_split': '拆分检索＋分项'}
    r.table([('方法', '证据齐全', '引用齐全', '得分点齐全', '缺失评判')] + [(labels2[m], str(v['all_packed']), str(v['all_cited']), str(v['all_points_by_judge']), str(v['grade_missing'])) for m, v in reader['summary'].items()], [.32,.17,.17,.18,.16])
    r.small('表中计数分母均为 27。“得分点齐全”来自同模型初审，引用齐全仅检查指定页覆盖。1 题评判输出不完整，四组均保留缺失项，未从分母剔除。')
    r.text('分项解析器对每个回答部分独立检查引用。第一部分的合法页号不能为第二部分无来源的内容背书；支持的部分保留，缺证据的部分显示缺口。这解决引用格式与部分拒答契约，尚未实现逐句语义蕴含判断。')
    r.text('不能只按得分点齐全判定成功：模型可能依靠预训练知识回答题目，而指定证据并未进入上下文。反之，参考页齐全也不保证回答完整。新增实验因此并列展示三个环节，保留无支持内容与缺失评判字段。')
    r.text('助手另查 3 题的 12 份答案发现明确评判错误：纯 BGE 与真实服务把最终隐向量当作监督目标，并把 MLM 损失位置说成每个词，本地评判却认定两点均支持。原评分保留，反例另存 agent-case-review.json。因此表中得分点列只作为初审线索，不能直接当成正确率。候选未晋升默认策略。')
    r.finish()

    r.start('system', '8　课程系统与可操作证据', '把研究结果连接到实际使用路径')
    r.table([('模块', '研究验收时的覆盖与行为'), ('课件处理', '12 份 PDF、891 个物理页；890 页可索引正文。OCR 文本与原 PDF 物理页映射。'), ('全课问答', 'BGE 检索与锚点处理，最多 4 页 / 2800 token；本地 Qwen3 生成 1024 token 上限回答并映射来源。'), ('图谱浏览', '主图谱原始 239 实体/254 关系；审定视图 192 实体/54 关联。另有第 7、10、12 讲版本，均可跳转原页。'), ('问答恢复', '请求先保存为后台任务；停止前台等待后，刷新可恢复同一请求，避免重新生成。'), ('研究页面', 'B+C 联合审核读取实际结果与校验记录；历史实验另有入口。'), ('数值试点', '公开 DROP 上验证的差值校验以独立试点呈现；显示原回答、操作数、校验式与来源。')], [.24,.76])
    r.text('上述表格记录冻结研究验收版本。其890页文本不等于40页LightRAG范围；2026-11-13新增的全课程图谱和Qwen2.5讲解阅读器见第9.7–9.9节。旧发布清单1,896项均有处置结论，有据条目显示原文，389项隔离、158条旧候选结档。原研究与最新工程更新分别记录。')
    r.text('核心工程风险是来源身份正确却语义不受支持。历史修复版曾将缺少行内引用的生成内容转为原文摘录后展示；后续讲解阅读器改为段落引用与单列补充。产品持续提供原页核对，研究记录支持性错误，不将引用格式正确解释为语义正确。')
    r.finish()

    r.start('acceptance', '9　工程验收与浏览器实测', '安装、离线测试和真实交互分别留证')
    r.table([('检查', '结果'), ('离线后端回归', '完整回归 592 项通过、2 项跳过。含规则计算、缺规则拒答、歧义输入与行号越界测试。'), ('前端测试 / 构建', acceptance['frontend']), ('干净虚拟环境', acceptance['clean_environment']), ('外部调用', '新增研究使用本机模型与向量服务。历史研究账本保留，无新增付费云 API 请求。'), ('历史浏览器交互', '第 10 讲关系→PDF 25；冻结公式题→PDF 27；Esc 关闭回焦；真实问答；停止等待→刷新→恢复。'), ('响应式', acceptance['responsive'])], [.3,.7])
    r.figure(ROOT / 'research/bc_round/browser/frozen-formula-source.png', 225, '图 2　冻结公式题可直接打开原课件；平均损失公式可在原图核对。')
    r.small('审定图谱已另建服务索引：192 实体、54 关联，全部修订向量由本地 BGE 重新生成；原索引继续用于历史复现。')
    r.small('构建成功和离线测试只说明对应契约通过；实际模型回答质量由研究表单独报告。新环境安装日志和检查结果位于 research/bc_round。')
    r.finish()

    r.start('semantic-audit', '补充　跨章节答案逐题复查', '区分历史自动评分与内容审核')
    r.text('助手对原有 27 道生产服务答案逐题比较冻结参考得分点与引文，判定 7 道得分点完整、10 道有遗漏、10 道存在明确内容错误。该结果为已暴露样本的回顾性审核，不是人工 Gold 或新确认集，也未逐句认证全部引用。')
    r.table([('错误类型','真实案例与修订要求'),('概念混淆','把关系抽取说成实体识别，把词性标注说成词义消歧；应分别核对任务目标。'),('公式与监督对象','把隐向量当标签，Viterbi 首步漏发射概率；应核对公式原图和变量定义。'),('答案遗漏','ELMo 漏任务相关加权、RLHF 漏排序监督；按问题要点分别要求证据。')],[.25,.75])
    r.text('本次独立审定图谱重新生成 192 个实体与 54 条关系向量。真实 BERT 问答通过；Word2vec 遇到行内引用缺失时，转为逐字核对的原文摘录。两道功能检查不构成新的整体正确率证明。')
    r.text('新版 HTTP 验收将这两问分行编号输入，两部分分别返回课件来源。引用回退逐条核对，剔除不匹配的摘录并对重复原文去重。指定不存在的物理页时，接口明确拒答，引用与模型调用均为零。')
    r.small('逐题理由与原答案哈希：research/release_review/production-semantic-review.json。原自动评判保留不覆盖。')
    r.finish()

    confirmation = new_course_results()
    if confirmation:
        path, manifest, result = confirmation
        summary = result['summary']
        singles, cross, refusal = [summary[k] for k in ('single', 'cross', 'scope_refusal')]
        r.start('new-course-study', '补充　新页问答验证', '保留基线与失败结果，分开统计题库与测试')
        r.text(f"学习题库增加 {manifest['counts']['practice']} 道短答。新测试含 {singles['n']} 道单问、{cross['n']} 道跨 PDF 并列双问和 {refusal['n']} 道明确指定不存在物理页的控制。单问与双问共享子题，新测试与旧题同属 12 份课程 PDF。")
        rows = [('子集', '测量', '整问基线', '分问或页范围校验')]
        for title, group, metric, metric_name in [('单问', singles, 'joint', '参考短语＋参考页'),
                ('跨 PDF 双问', cross, 'all_in_context', '证据入上下文'), ('跨 PDF 双问', cross, 'all_cited', '参考页齐全'),
                ('跨 PDF 双问', cross, 'joint', '参考短语＋参考页'), ('指定页控制', refusal, 'refused', '无引用且明确拒答')]:
            n = group['n']
            rows.append((title, metric_name, f"{group['production'].get(metric, 0)}/{n}",
                         f"{group['explicit_split'].get(metric, 0)}/{n}" if 'explicit_split' in group else '沿用基线'))
        r.table(rows, [.23, .29, .18, .30])
        w = result['cross_joint_paired']
        r.text(f"双问合取指标逐题比较为 {w['wins']} 胜、{w['ties']} 平、{w['losses']} 负。拆分复用真实单问结果，每部分最多 4 页，整问基线共最多 4 页。两者消耗不同，差异同时包含拆分和证据预算变化。")
        r.small(f"整问生成失败 {cross['production'].get('error', 0)} 道，仍计入 40 题分母。")
        r.text('参考短语按规范化后的连续字符串匹配，翻译和等价表述可能失配。参考页命中也不能证明所有表述受支持。双问明确写出两项任务，结论适用于这种输入，历史隐式跨章节与多跳错误仍需单独验证。')
        r.small('逐题得分、原始响应、分项合成结果与协议：' + path)
        r.finish()

        replay_path = ROOT / path / 'quote-alignment-replay.json'
        if replay_path.exists():
            replay = read(replay_path)
            if replay['results_sha256'] != sha256((ROOT / path / 'results.json').read_bytes()).hexdigest():
                raise ValueError('Quote replay refers to different evaluation results')
            r.start('quote-replay', '补充　原文对齐修复与回放', '同一批模型回执，隔离后处理改动')
            receipts = replay['receipts']
            r.text(f"模型有时合并 OCR 换行，使真实摘录在字符串核对时失败。新实现只在规范化后能唯一定位时恢复索引中保存的连续原文。对同一批回执离线重放，共 {receipts.get('repair_receipts', 0)} 份，旧规则接受 {receipts.get('exact_accepted', 0)} 份，新规则接受 {receipts.get('aligned_accepted', 0)} 份。重放新增模型调用为零。")
            r.table([('子集', '参考短语＋参考页', '逐字校验', '原文对齐后'), *[
                (title, '整问或单问', f"{group['exact']['joint']}/{group['n']}", f"{group['aligned']['joint']}/{group['n']}")
                for title, group in [('单问', replay['summary']['single']), ('双问', replay['summary']['cross'])]
            ], ('双问', '分别检索回答', f"{cross['explicit_split'].get('joint', 0)}/{cross['n']}",
                f"{replay['summary']['cross']['split_aligned']['joint']}/{cross['n']}")], [.18,.30,.26,.26])
            spot_path = ROOT / path / 'semantic-spot-review.json'
            if spot_path.exists():
                spot = read(spot_path)
                r.text(f"每讲抽取一题，共 {spot['n']} 道单问。助手逐题核对所问得分点，完整回答由 {spot['before'].get('complete', 0)} 道增至 {spot['after'].get('complete', 0)} 道。BPE、语音歧义和极大似然题恢复了有效原文。此抽查保留原始输出与逐题理由。")
            r.text('失败仍有两类。引用了正确的其他讲次，可能漏记在指定页指标中。引用了相关主题却没回答所问事实，例如用 BART 架构简介回答输出层运算，仍是内容错误。对齐修复只解决摘录匹配，后续应验证证据是否直接回答问题。')
            r.small('可重算回放：python -m research.replay_course_quote_alignment。真实 BART 请求留在 research/course_confirmation_v2/http-aligned-bart.sse。')
            r.finish()

    fair = followup_result('course_reader_fair')
    line = followup_result('course_line_reader')
    if fair and line:
        r.start('fair-followup', '补充　同预算跨章节对照', '控制页数与生成上限后再评价读者')
        r.text('旧 27 道隐式跨课件题重新执行三组对照。整问与同页分项使用完全相同的证据。拆分组复用历史的两条问题检索提示。三组均限制最多 4 页、2800 个 cl100k_base 原文 token、512 个生成 token。额外指令与结构化包装不计入原文上限。')
        names = {'whole': '整问', 'facet_same_pages': '同页分项', 'facet_split_pages': '拆分检索＋分项'}
        r.table([('方法', '任务数', '参考页齐全', '引用齐全', '失败')] + [
            (names[k], str(v['n']), str(v.get('all_packed', 0)), str(v.get('all_cited', 0)), str(v.get('error', 0)))
            for k, v in fair[1]['summary'].items()], [.32,.17,.17,.17,.17])
        r.text('拆分检索把参考页覆盖从 3/27 提至 8/27，但引用齐全降为 0/27。逐字绑定要求模型复制连续引文，遇到网页链接或复杂 OCR 时会拒绝展示。两个失败保留在分母和账本，其中一次因中断留下未确认回执。')
        l = line[1]['summary']
        r.text(f"后续沿用相同拆分页，改为行号取原文，再用同模型不同提示复核支持性。绑定 {l['bound_parts']}/54 项，复核放行 {l['approved_parts']}/54 项，两处参考页全引用 {l['line_checked_all_cited']}/27。额外复核产生一次模型请求，不能按同推理成本与三组主对照比较。")
        semantic = read(line[0] / 'assistant-semantic-review.json')
        c = semantic['counts']
        r.table([('助手逐题复查', '数量'), ('参考得分点基本齐全', str(c['point_complete'])), ('仍有遗漏', str(c['incomplete'])),
                 ('明确错误', str(c['error'])), ('两部分均未展示', str(c['withheld']))], [.68,.32])
        r.text('复核器放过 Brown/Penn Treebank 混淆及 Viterbi 首步漏发射概率，还误删了正确的 SPO 结论。仅靠相同小模型自检无法补齐语义质量，候选继续保留在研究入口。逐题复查按参考要点判定，引用蕴含仍需额外核对。')
        r.small('冻结输入与回执：' + fair[0].relative_to(ROOT).as_posix() + '；行号复查：' + line[0].relative_to(ROOT).as_posix())
        r.finish()

    bridge = followup_result('course_bridge_validation')
    if bridge:
        r.start('bridge-followup', '补充　规则串联与删证据实验', '用可执行规则处理限定类型的课程练习')
        r.text('助手根据课件规则编写 6 道场景题，覆盖 BPE→哈夫曼合并、下一字符→独热标签、BPE→二元历史三类串联。每类两个参数变化。固定原文条件为两条齐全、仅第一条、仅第二条、全部移除，24 次模型调用均保留原始作答。')
        rules = read(bridge[0] / 'rule-replay.json')
        names = {'both': '两条原文', 'only_first': '仅第一条', 'only_second': '仅第二条', 'none': '无原文'}
        r.table([('条件', '模型尝试作答', '模型答对', '规则组件答对', '组件拒答')] + [
            (names[k], f"{v.get('raw_attempt', 0)}/6", f"{v.get('raw_correct', 0)}/6", f"{rules['summary'][k].get('correct', 0)}/6",
             f"{rules['summary'][k].get('withheld', 0)}/6") for k, v in bridge[1]['summary'].items()], [.24,.19,.19,.19,.19])
        r.text('完整原文下模型只有 1/6 正确，常复用课件示例数值或错误词表位置。删掉一条规则的 12 次输入均尝试给出最终值，无原文仍有 4/6 尝试。结构检查拦截缺规则最终值属于程序控制，原始作答已单独记录。')
        r.text('规则组件按显式字段执行频次选择、最小权重合并、下一个字符定位、词表索引和一轮相邻对合并。先核对规则来源指纹，再保留能执行的中间步。两条规则完整时 6/6 算对，缺规则 18/18 保留缺口。该结果适用于这三种明确形式，六题共享模板，属于组件回归。')
        r.text('题库页已经提供可编辑的规则练习。浏览器验证了三种示例、自定义参数与原页跳转；真实 HTTP 的 6 道计算均正确，频次并列且未指定取舍时明确拒绝计算。')
        r.figure(ROOT / 'research/fair-reader-rule-ui.png', 215, '图 3　规则练习显示中间量、结果和两处课件依据，输入可修改。')
        r.finish()

    equal = followup_result('paper_equal_supplement')
    if equal:
        r.start('equal-followup', '补充　等长证据补充对照', '固定首段原文后替换正文类型')
        n = equal[1]['n']
        r.text(f'从旧 80 题按文档选择长度符合条件的 {n} 题，农业 4、计算机 3、法律 4、混合 4。选择只读稳定哈希及候选长度。两组保留相同首段原文，再加入 192 个本地 Qwen tokenizer token 的第二段原文或图谱描述。模型、提示和 128-token 输出上限相同。')
        r.table([('补充内容', '短语命中', '短语＋原文引用', '参考原文进入上下文')] + [
            ('原文' if k == 'text_supplement' else '图谱描述', f"{v['answer_match']}/{n}", f"{v['grounded_answer']}/{n}", f"{v['gold_in_context']}/{n}")
            for k, v in equal[1]['summary'].items()], [.28,.24,.24,.24])
        w = equal[1]['graph_relative_to_text']
        r.text(f"图谱补充相对原文补充为 {w['wins']} 胜、{w['ties']} 平、{w['losses']} 负。正文长度匹配后，本批未观察到合取指标净收益。样本小且来自旧题，不能据此断定两种补充等效。")
        r.text('这一对照固定了主原文与补充正文长度。两组包装字段和证据性质仍有差异，原文补充可能带入新的事实，图谱补充则是生成描述；因此估计的是本地候选的证据替换效果。没有把这组结果解释成图谱算法的普遍优势。')
        r.small('原始输入、模型分词切片及 30 份回答：' + equal[0].relative_to(ROOT).as_posix())
        r.sub('2026-11-09 研究版验收')
        r.text('同预算 81 份输出、行号读者 27 份输出、删证据 24 份输出、等长补充 30 份输出已校验。后端 592 项通过、2 项跳过，前端测试、生产构建与包体预算通过。新模型账本含 189 次请求，其中 187 次成功、1 次失败、1 次中断回执未确认。失败处置保留，校验未新增生成请求。')
        r.small('复核入口：python -m research.verify_course_followup；浏览器与接口证据：research/fair-reader-rule-ui.png、research/fair-reader-http.json。')
        r.finish()

    fixes_path = ROOT / 'research/current_gap_fixes/acceptance.json'
    if fixes_path.exists():
        fixes = read(fixes_path)
        if not fixes['passed']:
            raise ValueError('当前生产修复尚未通过验收')
        r.start('release-fixes', '9.6　生产修复与最新验收', '2026-11-13 · 研究记录与服务发布分别保留')
        r.text('严格审计定位了 24 项实现、质量保护或验收问题。本轮在生产服务层逐项处理；冻结的课程阅读器、来源定位器、分项阅读器和原始实验结果保持不变。旧实验回答没有改写成新版本成功结果。')
        r.table([('问题组', '发布行为与验证'),
            ('来源与图谱', '检索前和最终返回前检查资料状态与 PDF 指纹；归档来源及依赖它的合并图谱条目不再展示。完整清单覆盖来源、词法库、GraphML 和向量文件。'),
            ('页范围与双问', '页约束在检索前生效，接受常见标点和文件名表达；双问分别执行页约束，分别保留范围、预算、耗时和来源。'),
            ('事实表述保护', '自由生成内容须转为实际存在的原文摘录后发布。模型支持性结论仅作候选诊断，不能作为发布事实的真值。'),
            ('会话与恢复', '按消息位置读取历史，同会话请求顺序执行；请求号在发送前保存，404 解除阻塞。生产账本保留每次失败及后续重试。'),
            ('校验与题库', '从冻结请求和响应重放输出、重算核心指标、重执行规则运算；规则回放绑定自身指纹。240 题使用组合清单与组合版本。'),
            ('交互与交付', '输入改变后废弃旧计算响应；按练习加载所需规则。安装包包括运行模块，已在工作区外验证安装、导入和健康接口。')], [.22,.78])
        r.sub('当前验收证据')
        r.text(f"后端 {fixes['backend']['passed']} 项通过、{fixes['backend']['skipped']} 项跳过；前端 {fixes['frontend']['passed']} 项通过，生产构建和包体预算通过。{fixes['live']['cases']} 组真实调用覆盖文本、指定页、缺页、双问、普通图谱、核验图谱与数值试点。异常场景另由隔离回归测试验证。")
        r.text('新增离线核对检查 162 个任务输出及 189 条请求账本，保留 1 次失败和 1 次未确认中断。字段篡改、来源变更及错误汇总不能因文件存在而被判为通过。校验没有新增模型生成请求。')
        r.small('证据：research/current_gap_fixes/acceptance.json；backend-regression.log；live-verification.json；wheel-verification.json；research/followup-release.json。')
        r.finish()
        r.start('release-proof', '当前发布的行为与边界', '可复核的工程结果，不替代独立语义评测')
        r.sub('可修改的规则练习与课件原页')
        r.text('真实页面将候选频次改为 xy=13、yz=4，其他树权重改为 2、8，得到合并结果 10；中间量保留选中的 xy 及频次 13。两条规则仍连接各自课件原页，每次运算不调用模型。')
        picture = ROOT / 'research/current_gap_fixes/ui-source-page.png'
        if picture.exists():
            r.figure(picture, 300, '图　规则来源打开到第 4 讲 PDF 物理第 27 页，并高亮 BPE 连续字符对合并原文。')
        r.sub('发布取舍')
        r.text('上述验收版本采用可定位的原文摘录，数值试点另由运算校验处理。后续生产问答已改为独立指令模型讲解与逐段课件引用，解决正常解释被逐字规则替换的问题；全课程图谱与当前工程验收见后面的工程更新页。旧实验结果保持原模型、提示和范围，不随生产改动重算。')
        r.text('前文 27 题和新页 120 题的负面结果继续保留。工程修复通过、题库扩大及请求成功均不换算为语义正确率，也不作为教师 99-100 分的评分承诺。下一阶段仍按第 11 节的新来源确认与机制对照推进。')
        r.small('详细对应关系：docs/GAP_REPAIR_COMPLETION_2026-11-13.md；初始审计：docs/PROJECT_GAP_AUDIT_2026-11-09.md。')
        r.finish()

    full_graph_pointer = ROOT / 'data/course_graph/active.json'
    if full_graph_pointer.exists():
        from backend.course_graph import CourseGraphService
        from backend.store import Store
        from backend.parsing import digest
        target, ready, graph, _ = CourseGraphService(ROOT, Store(ROOT / 'data')).load()
        acceptance_path = ROOT / 'data/acceptance/full-course-graph/live-verification.json'
        acceptance = read(acceptance_path)
        if not acceptance.get('passed') or acceptance['graph_id'] != ready['id']:
            raise ValueError('Full-course graph HTTP acceptance is missing or belongs to another release')
        m = graph['metrics']
        r.start('full-course-coverage', '9.7　全课程知识图谱：覆盖与组织', '工程更新 · 12讲统一发布')
        r.text(f"本次生产构建扫描全部 {m['scanned_text_pages']} 页非空文本，并为 {m['physical_pages']} 个物理页保存处置记录。规范概念统一命名、合并别名并保留跨讲来源；当前发布 {m['concepts']} 个概念、{m['semantic_relations']} 条有原文依据的知识关系。课程层级和概念归属单独计数。")
        rows = [('讲次与课程主题', '文本/物理页', '概念', '知识关系')]
        rows += [(f"{c['chapter']:02d}　{c['title']}", f"{c['text_pages']} / {c['physical_pages']}", c['concepts'], c['relation_count']) for c in graph['chapters']]
        r.table(rows, (.48, .20, .16, .16))
        r.small('表中同一概念可以出现在多讲，同一语义关系也可以得到多讲原文支持；各讲数量不能直接相加作为全课去重总数。')
        r.text(f"{m['cross_chapter_concepts']} 个概念跨讲共用，{m['pages_with_concepts']} 页命中规范概念，{m['pages_with_semantic_evidence']} 页提供最终发布关系的证据。封面、目录、练习、管理说明与无可用文本页有独立状态，不把资料扫描覆盖率解释为每页事实都已穷尽抽取。")
        r.small('旧的5页、40页及独立章节版本进入研究历史入口。学习入口默认全课程总览，可切换任意一讲、搜索概念、展开邻域、查看原页和导出图谱。')
        r.finish()

        r.start('full-course-method', '9.8　关系构建、审校与可追溯性', '实体归一化与语义关系分层')
        r.sub('构建过程')
        r.text('先用课程规范词表逐页识别概念及原始写法，只有实际命中的词条入图。重复内容合并来源，跨讲概念共享同一ID。关系候选由本地Qwen3-4B逐页受限抽取，主客体只能选择当前页的实体；随后检查原文字符范围、实体出现位置和关系类型，并由本地Qwen2.5-3B交叉核对。发布阶段再做谓词和类型筛选及助手逐条审校，排除不支持项。')
        r.text('最终发布关系全部由助手重新审读原页后选取或重建；未选入的模型候选均明确结档排除。原始候选、排除理由、模型判定和助手处置分别保存。自主审校是AI辅助工程审核，不标记为人工Gold。所有处理在本机执行，付费请求为0。')
        r.sub('知识关系实例')
        names = {n['id']: n['label'] for n in graph['nodes']}
        examples = sorted(graph['edges'], key=lambda e: (e['source'] not in ('lstm', 'bert', 'transformer', 'hmm', 'kg', 'word2vec'), e['id']))[:5]
        source_map = {s['chunk_id']: s for s in read(target / 'sources.json')}
        rows = [('主语 → 关系 → 宾语', '原页依据')]
        for edge in examples:
            source = source_map[edge['evidence'][0]['page_key']]
            rows.append((f"{names[edge['source']]} → {edge['label']} → {names[edge['target']]}", f"{source['name']} / PDF {source['page_start']}"))
        r.table(rows, (.62, .38))
        r.small(f"仅统计概念与语义关系时，孤立概念为 {m['semantic_isolates']} 个，最大连通分量为 {m['semantic_largest_component']} 个概念。课程根节点和章节归属不计入这些连通性指标。")
        r.finish()

        r.start('full-course-acceptance', '9.9　当前工程验收与提交材料', '可运行、可追溯、可重建')
        r.text(f"全课图谱HTTP验收完成 {len(acceptance['checks'])} 项检查，包含12讲逐一访问、概念别名搜索、语义路径、原页定位、无结果查询和多格式导出。版本校验、文件哈希和关系端点检查通过；工程验收用例用于验证功能，不作为新的独立问答准确率评测。")
        r.text('默认全课问答使用独立的Qwen2.5-3B讲解阅读器，检索后生成定义、用途、机制或比较，并为每段绑定真实课件引用。课件外的补充单列；指定页问题限制在该页，缺页直接返回证据不足。旧40页LightRAG研究与其五模式实验继续保留原版本。')
        r.table([('提交内容', '用途'), ('B+C整合报告与冻结实验记录', '说明论文机制、对照、结果、反例与研究规划'), ('完整项目源码及生产前端', '运行课程问答、全课图谱、课件和研究工作台'), ('图谱JSON / GraphML / CSV与逐页记录', '复核规范概念、关系类型、证据和覆盖范围'), ('离线审阅启动与安装说明', '无模型下载时查看图谱、课件和既有研究结果'), ('构建与验收脚本、文件校验清单', '复查输出并在修改课件后重建版本')], (.47, .53))
        r.small('发布证据：data/course_graph/active.json、发布版本ready.json与quality-audit.json；HTTP验收：data/acceptance/full-course-graph/live-verification.json。')
        r.small('当前全课程图谱属于课程工程扩展，不替换前文官方LightRAG机制复现，也不将图谱节点数量或接口成功率换算为研究增益。')
        r.small('图谱JSON校验：' + digest(target / 'graph.json')[:32] + '；完整SHA-256保存在发布清单中。')
        r.finish()

    r.start('reflection', '10　自己的思考与方法取舍', '以失败定位系统瓶颈')
    r.sub('10.1 RAG 的错误应按链路拆解')
    r.text('最初容易把答案差归因于模型规模或检索算法。但本项目发现，正确原文可以在检索阶段出现，却在打包时被图谱描述挤出。只优化检索 Recall 不一定改变生成输入。合理诊断顺序是：来源是否存在、是否被检索、是否进入上下文、是否被正确解释、引用是否支持结论。每一步需要自己的证据。')
    r.sub('10.2 好的基线决定结论是否可信')
    r.text('原文优先对图谱优先的 50 个百分点提升很醒目，但相对普通文本只净增 1 题。若忽略这个强基线，会把适配错误修复误报为算法创新。我的取舍是保留简单文本默认，把图谱用于结构探索和待验证的多来源任务，并通过消融识别图谱真正增加的信息。')
    r.sub('10.3 回答完整与忠实需要共同约束')
    r.text('跨课件问题可被拆成多个部分，但拆分同时可能放大无证据作答。分项引用检查能防止一个合法页号为整段回答提供表面背书，却仍不能完成语义判断。未来更有价值的目标是“有证据的完整回答”：缺一部分证据时明确指出该部分缺口，而不是追求表面上全部答完。')
    r.sub('10.4 工程研究可以形成反馈')
    r.text('来源查看器让错误可见，冻结数据与账本让错误可重现，单因素对照让错误原因可检验，再由验证决定发布范围。公开组件结果、课程迁移和用户界面验收分别报告，能避免把组件成功当作整个系统成功。')
    r.finish()

    r.start('plan', '11　后续规划与答辩组织', '给出假设、对照和停止条件')
    r.table([('阶段', '具体实施', '验收与停止条件'), ('优先 1：来源隔离确认', '另选未参与开发的来源；冻结 60 题，含事实、比较、真正跨来源和不可回答题；先冻结提示和策略。', '按来源聚类报告差值和区间。若完整度提升而支持性下降，则不替换默认。'), ('优先 2：图谱机制', '固定原文和模型，分别改变抽取上限、补抽次数；比较 local/global/hybrid，记录连通性、覆盖和调用成本。', '一次只改变一个因素；若覆盖改善而答案无益，转向读者诊断。'), ('优先 3：证据依赖', '对必要双来源题设置完整、删 A、删 B、无证据四条件；分项标注支持与缺口。', '删除来源后仍完整编答计为忠实度失败，不因关键词齐全判成功。'), ('优先 4：迁移与性能', '在新课程公式题确认数值组件；隔离机器负载测冷启动、首答、缓存和 P95。', '正确性、支持性、时延分别报告；无收益时保留更简单实现。')], [.21,.45,.34])
    r.text('本轮已完成新页 120 题测试、同预算 27 题对照、六道四条件删证据与等长补充。新页仍来自同一批课件，六道串联题共享三种模板。下一阶段优先级为新来源确认，再检查扩大原文依赖任务时的语义支持与拒答。')
    r.sub('八分钟答辩顺序')
    r.text('1 分钟说明 B+C 统一问题；1 分钟解释 LightRAG 与复现差异；2 分钟展示 80 题强弱基线及消融；1 分钟解释跨课件负面结果与系统取舍；2 分钟演示课程问答、原页、图谱关系和研究面板；1 分钟说明自己的思考与下一步验证。')
    r.text('关键答辩回答：复现的是官方检索机制与缩小比较，不是原论文完整表格；最大提升针对项目适配层；Silver 来自自动及助手复核；系统默认策略由强基线和支持性决定。')
    r.finish()

    r.start('references', '附录　复核入口与参考文献', '所有主要数字回到冻结记录')
    for label, name in [('题集审核', 'audit'), ('80 题消融', 'packing'), ('27 题读者', 'reader')]:
        r.small(f"{label}：{folders[name].relative_to(ROOT).as_posix()}；protocol / outcomes 或 reviews / verification。")
    r.small('工程验收：research/bc_round/acceptance.json；原审查及详细改进措施：docs/BC_EXCELLENCE_REVIEW_AND_PLAN.md；复跑入口：docs/BC_DELIVERY_GUIDE.md。')
    r.sub('主要复跑命令')
    for command in ['python -m research.bc_course_audit run', 'python -m research.bc_packing_ablation run', 'python -m research.bc_reader_study run', 'python scripts/verify_review_workspace.py -q', 'npm --prefix frontend test && npm --prefix frontend run build']:
        r.small(command)
    r.text('已有输出按冻结版本复用。运行前保持本地模型与向量服务可用；修改协议或代码会产生新版本，不覆盖旧实验。原始研究协议中的请求与 token 预算继续生效。')
    r.ref('[1] Guo Z, Xia L, Yu Y, Ao T, Huang C. LightRAG: Simple and Fast Retrieval-Augmented Generation. Findings of EMNLP 2025: 10746–10761. DOI: 10.18653/v1/2025.findings-emnlp.568.', 'https://aclanthology.org/2025.findings-emnlp.568/')
    r.ref('[2] Chen J, Xiao S, Zhang P, et al. M3-Embedding: Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation. 2024.', 'https://arxiv.org/abs/2402.03216')
    r.ref('[3] Yang A, Li A, Yang B, et al. Qwen3 Technical Report. 2025.', 'https://arxiv.org/abs/2505.09388')
    r.ref('[4] UltraDomain 数据集发布页，四域复现语料来源。', 'https://huggingface.co/datasets/TommyChien/UltraDomain')
    r.ref('[5] Dua D, Wang Y, Dasigi P, et al. DROP: A Reading Comprehension Benchmark Requiring Discrete Reasoning Over Paragraphs. NAACL-HLT 2019.', 'https://aclanthology.org/N19-1246/')
    r.finish()
    r.canvas.save()
    (ROOT / 'docs/BC_INTEGRATED_REPORT.md').write_text('\n'.join(r.md), encoding='utf-8')
    print(args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('author', 'student-id', 'class-name', 'teacher', 'date'):
        parser.add_argument('--' + field, default='')
    parser.add_argument('--output', type=Path, default=ROOT / 'output/pdf/NLP课程设计报告_BC整合版.pdf')
    build(parser.parse_args())
