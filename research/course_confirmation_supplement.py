"""Assistant-authored reserve questions from the course snapshot, before evaluation."""

# lecture, physical page, question, minimal answer span
RESERVE = (
    (3, 6, '课件在 NLP 基础任务中并列介绍了哪两类句法分析？', '组成成分句法分析（Constituent Parsing)和依存句法分析(DependencyParsing)'),
    (3, 10, '信息抽取把非结构化文本转化成哪一类输出？', 'structured information'),
    (3, 14, '从词的构造来看，什么是语言中最小的有意义单位？', '词素'),
    (3, 15, '句法学研究的两部分内容分别是什么？', '句子结构成分之间的相互关系和组成句子序列的规则'),
    (3, 17, '在语用学视角下，语境会影响语言理解的哪一方面？', '语义理解'),
    (3, 22, '汉语句子存在两种切分方式时，词法歧义在课件中归因于什么过程？', '词素组合成词'),
    (3, 26, '语义歧义中，同一个词的意义不同会造成什么影响？', '导致句子理解不同'),
    (3, 9, '课件把文本蕴含描述为哪一类语义关系？', 'a directional semantic relation between two texts'),
    (3, 24, '句法歧义又称结构歧义，这类歧义源自什么？', '词(或短语)的组合'),
    (3, 28, '课件用冬夏两种“能穿多少穿多少”的解释说明，理解语用依赖哪两类信息？', '语境背景和上下文'),
    (3, 32, '基于规则的 NLP 方法用什么形式把语言学知识引入处理流程？', '通过词汇、形式文法等制定的规则'),
    (4, 4, '课件指出词的形式和意义相结合，它在实际语言运用中还有什么特点？', '能够独立运用'),
    (4, 12, '在分析汉语文本之前，词语切分要把原句变成什么？', '单词序列'),
    (4, 13, '词形分析把一个词拆成哪些基本单位？', '语素'),
    (4, 14, '课件用土耳其语的组合式词形说明，直接列举词形会遇到什么困难？', '枚举所有词的词形变换难度极大'),
    (4, 26, '课件的 BPE 示例初始化时，使用什么特殊符号表示词尾？', '结束符</w>'),
    (4, 27, 'BPE 合并一个字符对后，下一轮应重新寻找哪类字符对？', '最高频连续字符对'),
    (4, 37, '课件介绍后期维特根斯坦的观点时，怎样解释词语的意义？', '一个词的意义在于它在语言中的使用'),
    (4, 28, '课件示例中，BPE 用已经学到的规则把 lowest 合并为哪两个片段？', '[low］+[est</w>］'),
    (4, 38, '在“苹果”可表示水果、公司或爱称的例子中，课件用什么信息来区分具体含义？', '上下文（Use）'),
    (5, 7, '用条件概率建立有向边时，边的起点对应哪个结点？', '条件概率的条件代表的结点'),
    (5, 9, '同父结构中，观察共同父节点后两个子节点之间的依赖关系如何变化？', '条件独立'),
    (5, 10, '在三节点的有向顺序结构中，观察哪个位置会隔断两端的信息？', '中间节点'),
    (5, 11, '对于两个独立原因指向同一结果的 V 型结构，给定结果后二者是否保持独立？', '不是条件独立的'),
    (5, 83, '天气 HMM 例子用什么可观测的量推断天气？', '海藻湿度'),
    (6, 13, '课件解释朴素贝叶斯如何扩展为 HMM 时，类别变量 Y 从单个值变为哪种形式？', 'Seq(序列)'),
    (6, 14, '课件区分硬模型与软模型时，软模型在分类任务中输出什么？', '输出概率'),
    (6, 86, '课件改造 MEMM 的局部归一化时，引入哪种归一化方式？', '全局归一化'),
    (6, 87, '词性标注的随机场例子中，每个位置随机赋予的值来自哪个集合？', '词性集合'),
    (6, 88, '马尔可夫随机场假设一个位置的赋值依赖于哪些位置？', '和它相临位置的赋值'),
    (6, 89, '课件在什么结构条件下把 CRF 称为线性链条件随机场？', 'X和Y有相同结构'),
    (7, 8, '在极大似然估计中，选择的参数应满足关于已观察样本的什么目标？', '能让这组数据出现概率最大'),
    (7, 14, '课件把模型训练解释为对哪种对象进行估计？', '参数的评估过程'),
    (7, 65, '课件给出的 NNLM 学习更新采用哪种参数优化算法？', '随机梯度下降'),
    (7, 64, '课件的 NNLM 代码中，存放词嵌入的 PyTorch 层是什么？', 'nn.Embedding'),
    (9, 12, '课件描述的负采样 Word2vec 优化，希望正例和负例的输出概率保持什么关系？', '正例的输出概率要大于负例'),
    (9, 89, 'NER 通用框架在上下文编码后用什么组件产生标签输出？', '标签解码器'),
    (8, 9, '人工神经元接收信号之后会做什么？', '产生输出'),
    (8, 10, '课件为何要求激活函数及其导函数尽可能简单？', '有利于提高网络计算效率'),
    (8, 11, 'Sigmoid 型激活曲线在输入两端有何特征？', '两端饱和'),
    (8, 13, '课件用哪种机器学习流程来替代 N-gram 的匹配、计数、储存和查找？', '训练-测试过程'),
    (8, 17, '课件 NNLM 的输出层用什么函数把分数转成概率？', 'softmax'),
    (8, 19, '课件的 PyTorch NNLM 实现用哪个模块构建词嵌入？', 'nn.Embedding'),
    (8, 37, '课件示例中的 CBOW 用什么方法组织输出层计算？', 'Hierarchical Softmax'),
    (8, 25, '课件所说的高密度词向量，其大多数分量具有什么特点？', '绝大多数是非0的'),
    (8, 26, '把短词向量用作机器学习特征时，对待调整参数数量有什么影响？', '参数更少'),
    (8, 29, 'Word2vec 如何界定目标词的上下文范围？', '出现在其指定窗口大小中的单词'),
    (8, 33, '从根到某个结点的路径长度乘结点权重，得到什么量？', '带权路径'),
    (8, 34, '哈夫曼树每轮优先合并怎样的两棵树？', '两个节点权值最小的树'),
    (8, 38, '课件描述的 Word2vec 负采样方案用哪个函数代替 softmax？', 'sigmoid'),
    (8, 43, '中心词与上下文词的角色可以互换时，建模公式需要满足什么性质？', '对称性'),
    (11, 16, 'BART 的文档旋转扰动中，新的文档起点是怎样选定的？', '随机选择输入文本中的一个单词，以该单词作为文档的开头'),
    (11, 24, 'GPT-3 的 few-shot 推理里，示例作为上下文时模型权重如何处理？', '模型权重不变'),
    (11, 39, 'DeepSeek-V2 的 MLA 把 KV 缓存压缩成什么形式？', '低秩潜在向量'),
    (11, 12, 'GPT 做单向建模时，当前文本位置能依赖哪个时段的信息？', '过去时刻的信息'),
    (11, 14, 'BART 对输入噪声进行重构的预训练方式归入哪类自编码器？', '去噪自编码器'),
    (11, 15, 'BART 文本填充中，连续片段被整体替换为什么？', '一个掩码标记'),
    (11, 21, '课件指出任务微调的标注成本来自哪项要求？', '每个下游任务都有标注'),
    (11, 31, '课程在 GPT-3.5／InstructGPT 的关系图中列出了哪两种指令对齐手段？', '指令微调+类人反馈'),
    (11, 35, '课件中的 Code Interpreter 通过什么执行方式为语言模型加入工具？', '在沙箱里执行Python'),
    (11, 42, '课件如何描述 Qwen3 对两种推理模式的组织？', '混合推理（thinking／non-thinking合一）'),
    (11, 43, '课件介绍世界知识扩展定律时，强调从预训练语料学到什么量会影响性能？', '世界知识量（worldknowledge）'),
    (12, 5, '用图结构表示知识时，图的边承载什么信息？', '实体之间的关系'),
    (12, 7, '按课件分类，概念知识图谱描述的是概念间哪种关系？', '子类关系'),
    (12, 8, '把事实表示为知识图谱三元组时，中间槽位是什么？', '关系'),
    (12, 15, '传统符号式知识图谱表示的优点是什么？', '可解释性强'),
    (12, 10, '从自然语言文本抽取知识图谱要素，课件列举了哪些信息抽取技术？', '实体识别、关系抽取'),
    (12, 11, '给以文字存储的知识图谱加入视频和图片，课件强调改善哪种能力？', '增强知识图谱的表达能力'),
    (12, 16, '设计知识图谱的物理存储时，除结构与语义之外，还要权衡哪些效率目标？', '知识存储的空间利用率以及检索查询效率'),
    (12, 17, '当有向标记图难以表示传递和自反关系时，课件建议用什么扩展 RDF？', 'RDFS/OWL本体语言'),
)


def freeze():
    """Fill the predeclared quotas with new source-bound questions before any answers are scored."""
    from collections import Counter, defaultdict

    import fitz

    from research.bc_reader_study import FrozenText
    from research.course_confirmation_v2 import BASE, compact, key, read_json, setup, similarity
    from research.paper_protocol import content_hash
    from research.public_benchmark import ROOT, sha256
    from research.reproduction_io import now, write_json

    pointer = BASE / 'draft-active.json'
    parent = ROOT / read_json(pointer if pointer.exists() else BASE / 'active.json')['folder']
    input_path = parent / 'draft-shortfall.json'
    index, historical, old_questions = setup()
    candidates = read_json(input_path)
    singles, practice = candidates['single'], candidates['practice']
    seen = {compact(q) for q in old_questions} | {compact(r['question']) for r in singles + practice}
    sources = {(int(s['name'].split()[0][3:]), s['page_start']): s for s in index.sources}
    reserves = []
    for i, (lecture, page, question, span) in enumerate(RESERVE):
        source = sources[lecture, page]
        if compact(span) not in compact(source['text']):
            raise ValueError(f'Reserve {i} span differs from source {lecture}:{page}')
        if any(similarity(question, old) >= .80 for old in seen if abs(len(compact(question)) - len(old)) < 12):
            continue
        seen.add(compact(question))
        reserves.append({'id': f'reserve-{lecture}-{page}-{i+1}', 'question': question, 'answer': span,
                         'source': source, 'new_reference_page': key(source) not in historical,
                         'review_route': 'assistant_authored_from_frozen_ocr'})
    eval_pages = {key(r['source']) for r in singles}
    practiced_pages = {key(r['source']) for r in practice}
    grouped = defaultdict(list)
    for row in singles:
        grouped[row['source']['name']].append(row)
    for row in reserves:
        doc = row['source']['name']
        page = key(row['source'])
        if len(grouped[doc]) < 5 and row['new_reference_page'] and page not in eval_pages | practiced_pages:
            grouped[doc].append(row)
            eval_pages.add(page)
    if len(grouped) != 12 or any(len(rows) != 5 for rows in grouped.values()):
        raise ValueError(f'Unfilled 5-per-lecture evaluation quota: {[(k,len(v)) for k,v in grouped.items()]}')
    singles = [row for rows in grouped.values() for row in rows]
    names = sorted(grouped, key=lambda n: int(n.split()[0][3:]))
    counts = Counter(r['source']['name'] for r in practice)
    for row in reserves:
        doc = row['source']['name']
        if counts[doc] < 10 and key(row['source']) not in eval_pages:
            practice.append(row)
            counts[doc] += 1
            practiced_pages.add(key(row['source']))
    if len(practice) != 120:
        raise ValueError(f'Unfilled 10-per-lecture practice quota: {dict(counts)}')
    cross = []
    for i in range(40):
        left = grouped[names[i % 12]][i // 12]
        right = grouped[names[(i + 1 + i // 12) % 12]][(i // 12 + 2) % 5]
        cross.append({'id': f'cross-{i+1:02}', 'parts': [left, right],
                      'question': f'（1）{left["question"]}\n（2）{right["question"]}'})
    store = FrozenText(index, {}).store
    ref = []
    for i in range(20):
        source = grouped[names[i % 12]][0]['source']
        with fitz.open(store.document(source['document_id'])['path']) as pdf:
            page = pdf.page_count + 1 + i // 12
        ref.append({'id': f'scope-{i+1:02}', 'question': f'请引用《{source["name"]}》PDF物理第{page}页的原文概括该页内容，仅使用这一页。',
                    'document_id': source['document_id'], 'page': page})
    cohort = {'single': singles, 'cross': cross, 'scope_refusal': ref, 'practice': practice}
    spec = {**read_json(parent / 'protocol.json')['spec'], 'draft_parent': parent.name, 'draft_sha256': sha256(input_path),
            'supplement_sha256': sha256(__file__), 'cohort_sha256': content_hash(cohort), 'model_outcomes_used': False}
    folder = BASE / content_hash(spec)[:24]
    write_json(folder / 'protocol.json', {'spec': spec, 'frozen_at': now()})
    write_json(folder / 'cohort.json', cohort)
    write_json(folder / 'cohort-manifest.json', {'sha256': sha256(folder / 'cohort.json'), 'frozen_at': now(),
               'counts': {k: len(v) for k, v in cohort.items()}, 'assistant_reserve': sum(r['id'].startswith('reserve') for r in singles + practice)})
    write_json(BASE / 'active.json', {'folder': folder.relative_to(ROOT).as_posix()})
    print(folder)


if __name__ == '__main__':
    freeze()
