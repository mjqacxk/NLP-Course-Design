"""Reviewable, source-bound questions and separate missing-evidence controls."""

import argparse
import csv
import json
import re
import shutil
from collections import Counter
from difflib import SequenceMatcher
from fractions import Fraction

from backend.course_text_index import CourseTextIndex, index_folder, read_json
from research.course_rounds import frozen
from research.expand_course_benchmark import canonical, LEAK, load, page_key, shingles, similar, source_records
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


INTERNAL_REFERENCE = re.compile(
    r'(?<![A-Za-z0-9_])[PSU]\d+(?:[.-]\d+)?(?![A-Za-z0-9_])|'
    r'\blec\d+\b|\.pdf\b|(?:不同|给出|给定的)课件片段|桥接术语', re.I
)
INSPECTED_REJECTIONS = {
    'ed92c846564c225b-1': 'Biographical date/decision is outside the benchmark emphasis.',
    '3058e570e1f16109-1': 'The same page and claim have a clearer authored item.',
    '3058e570e1f16109-2': 'Conflates students first meeting and the emergence of a mature language.',
    '9510e10f58339a4b-3': 'Turns a simplified slide description of FOXP2 into a sole causal claim.',
    'c794b460a785139f-4': 'The cited source gives dates but not the claimed theoretical foundation.',
    'ec5c1b57ed9ac082-2': 'The question asks for both mechanisms, but the answer supplies neither.',
    'ec5c1b57ed9ac082-3': 'The proposed comparison omits GPT-3 and makes an unsupported performance claim.',
    '943b7a2d6424e09f-1': 'Misattributes the historical GNMT description to the Transformer.',
}


# Values and mathematical notation below were checked against rendered PDF pages.
VISUAL = (
    ('nb-priors', (5, 27), '在朴素贝叶斯的 China 文档分类例子中，训练后的 China 与非 China 类别先验概率各是多少？',
     'China 类先验为 3/4，非 China 类先验为 1/4。',
     ('C=china', 'P(c)=1/4'), ('3/4', '1/4'),
     '原图表格的两列分别为 C=china 和 C!=china，先验行明确区分了 c 与 c 的补集。'),
    ('markov-tip', (5, 42), '课件中从 t 出发的字母马尔科夫链示例，状态序列 t→i→p 的生成概率是多少？请写出用到的三个因子。',
     '初始概率 P(t)=1.0，转移概率 P(i|t)=0.3、P(p|i)=0.6。三者相乘为 0.18。',
     ('p(t, i, p)=', '= 0.18'), ('1.0', '0.3', '0.6', '0.18'),
     '有向边图及下方推导均给出 1.0×0.3×0.6=0.18。'),
    ('coin-mle', (7, 12), '独立同分布投掷硬币 N 次，观察到 k 次正面。对该指定序列，正面概率 θ 的似然及极大似然估计分别是什么？',
     '似然为 θ^k(1−θ)^(N−k)，极大似然估计为 k/N。这里求的是指定序列的似然。',
     ('似然函数指的是', '"(N-k)/N"'), ('θ^k(1−θ)^(N−k)', 'k/N'),
     '原图公式中的 θ 和上标被 OCR 损坏，须使用原图或共同的公式转写。'),
    ('lstm-config', (9, 57), '课件给出的 LSTM 短文本分类 Sequential 实现中，词嵌入维度、隐藏层大小，以及实际启用的 recurrent_dropout 分别是多少？',
     '词嵌入维度 128，隐藏层大小 64，启用的 recurrent_dropout 为 0.25。',
     ('EMBEDDING_SIZE=128', 'recurrent_dropout=0.25'), ('128', '64', '0.25'),
     '以实际执行的 LSTM 构造行为准。0.2 出现在注释掉的代码中。'),
    ('opt-config', (10, 77), '课件 OPT 参数表中，OPT-350M 的层数、自注意力头数与嵌入向量维度分别是多少？',
     'OPT-350M 有 24 层、16 个自注意力头，嵌入向量维度为 1024。',
     ('24', '3.0e-4'), ('24', '16', '1024'),
     '原图第 2 行将 350M 与 24、16、1024 对齐。OCR 的列顺序有错位。'),
    ('masked-loss', (10, 48), '在以 cat 为目标的掩码词预测示例中，交叉熵的两个参数 e 和 p 各表示什么？请写出损失表达式。',
     'e 是被掩码词 cat 的 one-hot 向量，p 是掩码位置的输出概率分布。损失为 CrossEntropy(e,p)。',
     ('one-hot vector', 'Loss = CrossEntropy(e,p)'), ('one-hot', '掩码位置', 'CrossEntropy(e,p)'),
     '图中 e、p 与损失三个条目清晰，数学表达式可用 OCR 复查。'),
    ('nb-conditional', (5, 26), '课件的 China 分类例子里，训练词表大小是 6。加一平滑后，Chinese 在 China 类与非 China 类的条件概率分别是多少？',
     'China 类用 (5+1)/(8+6)=3/7。非 China 类用 (1+1)/(3+6)=2/9。',
     ('参数估计（学习）', '=2/9'), ('3/7', '2/9'),
     '原图明确区分 c 与补类。两类按分母的类别总词数 8、3 分别加上词表大小 6。'),
    ('markov-pos', (5, 43), '在课件名词、动词、形容词的马尔科夫链练习中，首词确定是名词，按“名词→动词→形容词→名词”出现的概率是多少？',
     '按转移矩阵，名词到动词为 0.5，动词到形容词为 0.2，形容词到名词为 0.4。首词确定时初始因子为 1，概率为 0.04。',
     ('状态集={s1:名词', 'P(O|M)=P(s1,s2,s3,s1|M)'), ('0.5', '0.2', '0.4', '0.04'),
     '从原图转移矩阵逐行取数。OCR 将第三行前两格乱序。'),
    ('rnn-text-gen-config', (9, 48), '课件的 RNN 文本生成代码中，两个 LSTM 层分别有多少单元？哪一层需要返回完整的时间序列给下一层？',
     '第一层 150 个单元，return_sequences=True。第二层 100 个单元。',
     ('model.add(LSTM(150', 'model.add(LSTM(100'), ('150', '100', 'return_sequences'),
     '原图中第一层显式设置 return_sequences=True，第二层没有。'),
    ('nb-sentiment', (6, 35), '课件用含 like 和 dislike 的四篇训练文档做情感分类。对测试词序列 like, like, like, movie, good，按训练词表做加一平滑并忽略词表外的 good，比较两类未归一化得分。预测是正面还是负面？',
     '正面。训练词表大小为 6，正负类先验为 3/4 和 1/4。正面得分为 (3/4)(6/14)^3(2/14)，负面为 (1/4)(1/9)^3(2/9)，前者更大。',
     ('Sentiment Polarity=Positive?', 'Test Data'), ('正面', '3/4', '1/4', '6/14', '1/9'),
     '原图中 d1 至 d3 为正，d4 为负。正类共 8 个词元，负类共 3 个；训练词表 6 个不同词。'),
)


# Each step records its own source and the exact OCR start/end anchors.
TEXT = (
    ('embedding-to-ner', 'cross_chapter',
     '如果给深度学习 NER 框架加入预训练的分布式词向量，课件列举了哪些可用方法？它们应放在框架哪一层？',
     '可用 Word2vec 或 GloVe，作为输入表示层中的预训练词嵌入。',
     (((8, 27), '1.预训练的word embedding', 'Glove (Pennington', '课件列举 Word2vec 和 GloVe 为预训练词向量选项。', 'Word2vec'),
      ((9, 89), 'Distributed representations for input', '输入表示层', '预训练词嵌入是输入表示层的组成。', '输入表示层')),
     '预训练词嵌入'),
    ('recognition-to-boundary', 'cross_chapter',
     '如果一项信息抽取任务需要识别句子里预先定义的实体类型，这项任务叫什么？完整输出还必须确定哪项位置属性？',
     '这是命名实体识别（Named Entity Recognition，NER）。除了判断实体类别，还要确定实体边界。',
     (((1, 81), 'Named entity recognition', 'Identifying pre-defined entity types in a sentence', '任务名称为命名实体识别。', 'Named Entity Recognition'),
      ((9, 88), 'NER包括两个内容', '(2)确定实体类别', 'NER 同时确定实体边界与类别。', '实体边界')),
     '命名实体识别'),
    ('markov-calculation', 'principle',
     '为什么马尔科夫链计算一条给定状态路径的概率时，可以只用初始状态概率和相邻状态之间的转移概率？',
     '无后效性使下一状态的条件概率只依赖当前状态。路径概率因此分解为初始状态概率与沿途相邻状态转移概率的乘积。',
     (((5, 39), '1.齐次Markov假设', '= p(qt = Sjlqt-1 = Si)', '无后效性意味着下一状态的条件概率只依赖当前状态。', '无后效性'),
      ((6, 41), '一个马尔科夫状态序列', '为初始状态的概率', '给定状态序列的概率是初始概率乘以各相邻转移概率。', '概率')),
     ''),
    ('co-reference-and-ner', 'cross_chapter',
     '对于文本中的“Tim”和随后指代他的“he”，共指消解与命名实体识别要分别输出什么？',
     '共指消解将 Tim 和 he 归到同一实体指称组。命名实体识别确定实体边界和实体类别，例如把 Tim 的实体类别标为人名。',
     (((2, 61), 'Co-references', '[Tim, he]', '共指消解把指向同一实体的 Tim 与 he 放到同组。', 'Tim'),
      ((9, 88), 'NER包括两个内容', 'PER：人名', 'NER 标实体的边界和类别，PER 表示人名。', '实体边界')),
     ''),
    ('constituency-vs-dependency', 'comparison',
     '以英语句法分析为例，成分句法分析所构建的树与依存分析中的 nsubj、dobj 等关系有什么区别？',
     '成分分析组织 NP、VP 等短语成分形成层次树。依存分析用 nsubj、dobj 等有标签的关系连接词与词。',
     (((1, 69), 'Building the syntactic tree', '(ROOT (S (NP', '成分分析构建包含 NP、VP 等短语节点的树。', 'NP'),
      ((1, 70), 'Building the dependency tree', 'dobj ( saw-2 , man-4 )', '依存分析构建词间依存树，关系如 nsubj 和 dobj。', 'dobj')),
     ''),
    ('knowledge-graph-formalisms', 'principle',
     '当有向标记图不能充分表示传递关系或自反关系时，课件提出如何扩展 RDF 表示？',
     '可用 RDFS/OWL 本体语言扩展 RDF，以描述普通有向标记图不足以表示的关系。',
     (((12, 17), '常用的有向图模型', '对RDF进行扩展。', '课件提出用 RDFS/OWL 扩展 RDF。', 'RDFS/OWL'),), ''),
    ('rnn-padding', 'principle',
     '课件的 RNN 句子分类示例如何确定固定输入长度，遇到长度不足的句子如何处理？',
     '统计语料中最长句子的长度作为输入长度，长度不足的句子用 PAD 补齐。',
     (((9, 56), '统计语料中最长句子长度', '不够的需要PAD', '以最长句子设输入长度，短句 PAD 补齐。', 'PAD'),), ''),
    ('manual-kg-limits', 'principle',
     '为什么完全依赖专家人工构建知识图谱时，会遇到覆盖范围和一致性问题？',
     '人工覆盖面有限，专家对同一知识的认知可能不同，难以用统一标准刻画，因而会带来不确定性和不准确性。',
     (((12, 32), '构建知识图谱最简单直接', '不准确性。', '人工覆盖面有限，专家认知不一致且难以采用统一标准。', '覆盖面'),), ''),
    ('word-sense', 'definition',
     '遇到同一个单词在不同语境可能表达不同含义，负责确定当前含义的词级 NLP 任务叫什么？',
     '词义消歧（Word Sense Disambiguation），根据上下文确定单词或实体在该处的确切含义。',
     (((2, 50), 'Word sense disambiguation', 'exact meaning of a word or entity', '该任务是词义消歧。', 'Word Sense Disambiguation'),), ''),
    ('relation-categories', 'definition',
     '关系抽取已经拿到一组实体，课件中的任务定义还对输出关系类型施加了什么限制？',
     '从一组预先规定的关系类别中识别实体之间的关系。',
     (((2, 63), 'Relationextraction', 'prespecified relation categories', '在预先规定的类别下识别实体间关系。', 'prespecified relation categories'),), ''),
    ('realization', 'definition',
     '输入是句法或语义表示，输出是自然语言文本，这一步在文本生成中叫什么？',
     '实现（Realization）。它把句法或语义表示转化为自然语言文本。',
     (((2, 74), 'Realization（实现)', '从句法/语义表示生成自然语言文本', 'Realization 把句法或语义表示变成文本。', 'Realization'),), ''),
    ('gen-example', 'principle',
     '逐字符 RNN 生成文本时，一旦从字符概率分布抽样得到新字符，下一轮送回网络的片段怎样更新？',
     '把抽到的新字符追加到当前片段末尾，再将更新后的片段输入网络。',
     (((9, 49), 'Feed the segment (with one-hot)', 'Append next_chartothe segment.', '抽样并追加字符，然后重复。', 'Append'),), ''),
    ('zero-pronoun', 'comparison',
     '对已经出现的代词判定其所指，与对被省略的代词进行处理，在任务对象上有什么区别？',
     '一般指代消解判断已出现的代词或名词短语指什么。零代词消解识别并解释被省略的代词。',
     (((1, 82), 'Anaphora Resolution', 'detects an interprets dropped pronouns', '普通指代处理出现的表达，零代词处理被省略的代词。', 'Zero-pronoun resolution'),), ''),
    ('pos-vs-chunk', 'comparison',
     '逐词词性标注与成分句法分析的输出单位有什么区别？',
     '逐词词性标注为每个词分配词性。成分句法分析输出组织词和短语成分的句法树。',
     (((9, 83), 'NLP中的序列标注任务', '词性标注(PoS tagging)', '词性标注是序列标注，给序列中的词分配标签。', '词性标注'),
      ((1, 69), 'Building the syntactic tree', '(ROOT (S (NP', '成分句法分析输出成分树。', 'syntactic tree')), ''),
    ('tagging-to-ner', 'cross_chapter',
     '一种序列标注任务识别句中预先定义的实体类型。课件给出的深度模型示例中，完成该任务的框架有哪些主要层次？',
     '该任务是命名实体识别。框架从输入层到输入表示层、上下文编码器、标签解码器，最后输出标签。',
     (((2, 59), 'Named entity recognition', 'Identifying pre-defined entity types in a sentence', '从描述识别任务是命名实体识别。', 'Named entity recognition'),
      ((9, 89), 'Tagdecoder', '输入层', '框架含输入层、输入表示层、上下文编码器和标签解码器。', '标签解码器')),
     '命名实体识别'),
    ('zero-probability-example', 'principle',
     '在朴素贝叶斯 China 分类示例里，若把类别内从未出现的 WTO 的条件概率直接估成 0，为什么可能抹掉其他词的证据？',
     '朴素贝叶斯将各词的类别条件概率相乘。WTO 这一因子为零时，China 类对应的整个乘积就为零，其他非零词因子无法抵消。',
     (((5, 30), 'MLE估计中的问题：零概率问题', 'P(WTO|China)', '未见词使该类别的条件概率乘积为零。', '零概率'),), ''),
    ('states-vs-time', 'comparison',
     '一阶马尔科夫模型只依赖当前状态，与状态转移独立于时间 t，分别限制了什么？',
     '前者限制历史依赖，只用当前状态决定下一状态的条件分布。后者限制时间依赖，同一对状态的转移概率不随时间 t 改变。',
     (((5, 39), '1.齐次Markov假设', '状态转移过程(随机过程)独立于时间t', '两个假设分别约束历史和时刻。', '无后效性'),), ''),
    ('innateness-vs-mechanism', 'comparison',
     '乔姆斯基语言习得理论中，天赋论假设、普遍语法和语言习得机制各自回答什么问题？',
     '天赋论假设解释语言能力的来源。普遍语法说明人类被假定先天具备的规则。语言习得机制解释这些规则怎样用于获得具体语言。',
     (((1, 29), '1，天赋论假设是哲学基础', 'Page 29', '三个概念分别对应来源、内容和实现方式。', '普遍语法'),), ''),
    ('ug-parameter', 'principle',
     '按普遍语法的参数观点，儿童怎样从共同的底层规则过渡到具体母语的语法？',
     '普遍语法提供共同原则和可变参数。儿童根据听到的语言环境设定参数，例如主语是否可省略，得到具体语言的语法。',
     (((1, 31), '参数：是不同语言之间存在差异的选项', '语法。', '根据语言环境设定可变参数。', '参数'),), ''),
    ('event-script', 'definition',
     '餐馆场景里从顾客入座到付款的若干事件具有部分先后约束，课件把抽取这种知识的任务称为什么？',
     '脚本学习（Script learning），抽取一组具有部分顺序的事件知识。',
     (((2, 70), 'Script learning', "'customer to pay'", '脚本学习抽取部分有序事件。', 'Script learning'),), ''),
    ('picture-theory', 'principle',
     '维特根斯坦前期的图像论如何解释一个命题为什么有意义？',
     '命题的结构与现实世界中事实的结构有逻辑对应，语言因此能够作为现实的图像。',
     (((4, 34), '核心观点：图像论', '存在逻辑上的对应关系。', '命题结构与现实事实在逻辑上对应。', '图像论'),), ''),
    ('dp-start', 'principle',
     '在动态规划中，定义转移方程之后为什么还要给出初始条件并确定计算顺序？',
     '初始状态和边界给递推提供起点。计算顺序保证计算当前状态之前，它依赖的状态已经求出。',
     (((6, 66), '3，确定初始状态与边界条件', '常是从小到大自底向上计算）。', '边界提供起点，顺序保证依赖项先计算。', '边界条件'),), ''),
    ('elmo-layers', 'principle',
     'ELMo 为什么允许不同下游任务对预训练网络的各层表示分配不同权重？',
     '各层特征的重要性随任务而变化。ELMo 对各层向量进行任务相关的加权整合得到词表示。',
     (((9, 37), 'ELMo将Ri中的所有向量整合', '得到词wi', '每层重要性随任务变化，做加权整合。', '加权'),), ''),
    ('mlm-vs-nsp', 'comparison',
     '掩码词预测与下一句预测的训练目标有什么区别？',
     '掩码词预测针对被遮盖位置的词，输出该位置的词概率分布。下一句预测判断给定的候选句是不是前句的下一句。',
     (((10, 48), 'Predict the masked word', 'Loss = CrossEntropy(e,p)', '掩码词预测针对掩码位置的真实词。', 'masked position'),
      ((10, 50), 'Predict the next sentence', 'developed by newton and leibniz', '下一句预测判断候选句是否为后续句。', 'next sentence')), ''),
    ('rlhf-flow', 'principle',
     '课件展示的 RLHF 流程里，人工对模型输出排序后，这些排序怎样间接影响大模型的更新？',
     '排序用于训练奖励函数去模拟人的偏好，再用奖励得分通过强化学习继续优化大模型。',
     (((10, 85), '标注人员对答索', '奖励函数', '人工排序供奖励模型学习。', '奖励函数'),
      ((10, 85), '步骤3：利用强化学习', '步优化大模型', '强化学习根据奖励继续优化。', '强化学习')), ''),
    ('typed-relation-to-ontology', 'cross_chapter',
     '系统先从给定类别识别实体间的关系，然后把它们写入 RDF。第一步叫什么？要表达普通有向标记图难以描述的传递关系时，应怎样扩展 RDF？',
     '第一步是关系抽取，从给定类别中识别实体关系。若普通有向标记图不足以表达传递关系，可用 RDFS/OWL 扩展 RDF。',
     (((2, 63), 'Relationextraction', 'prespecified relation categories', '从预先规定的关系类别识别实体间关系。', 'relation categories'),
      ((12, 17), '传递关系、自反关系', '对RDF进行扩展。', '可用 RDFS/OWL 扩展 RDF。', 'RDFS/OWL')), ''),
    ('mle-coin-vs-nb', 'cross_chapter',
     '用极大似然估计硬币正面概率与估计朴素贝叶斯的类别先验时，分子和分母分别来自怎样的计数？',
     '硬币用正面次数除以投掷总次数。类别先验用该类训练文档数除以训练文档总数。',
     (((7, 12), '似然函数指的是', '"(N-k)/N"', '正面概率估计使用正面次数与总投掷次数。', 'K/N'),
      ((5, 25), '学习：估计朴素贝叶斯分类器的参数', 'test set', '类别先验使用该类训练文档数与全部训练文档数。', 'training set')), ''),
    ('cbow-vs-elmo', 'cross_chapter',
     '课件把 CBOW、Skip-gram 用在什么词表示任务上？ELMo 在得到各层表示之后，又如何形成供当前任务使用的词表示？',
     'CBOW 和 Skip-gram 是训练 Word2vec 词向量的两种方法。ELMo 根据任务对各层特征做加权整合，形成供该任务使用的表示。',
     (((8, 27), '2.用神经网络模型训练', 'Word2vec (skip-gram, CBOW)', 'CBOW 与 Skip-gram 用于学习 Word2vec 词向量。', 'CBOW'),
      ((9, 37), 'ELMo将Ri中的所有向量整合', '得到词wi', 'ELMo 使用任务相关的加权整合。', '加权')), ''),
    ('mlm-vs-char-generation', 'cross_chapter',
     '掩码词预测和逐字符 RNN 文本生成都输出概率。前者如何使用这个分布训练，后者如何使用分布扩展文本？',
     '掩码词预测把掩码位置的概率分布与真实词的 one-hot 向量计算交叉熵。逐字符生成从概率分布采样一个字符，再追加到当前片段。',
     (((10, 48), 'one-hot vector of the masked word', 'Loss = CrossEntropy(e,p)', '训练用真实掩码词与预测分布计算交叉熵。', 'CrossEntropy'),
      ((9, 49), 'The neural network outputs probabilities', 'Append next_chartothe segment.', '推断时从分布采样并追加。', 'Sample')), ''),
    ('word-vs-character', 'cross_chapter',
     '应用中的下一词预测和课件的逐字符 RNN 生成，在每一步预测的单位和输出上有什么区别？',
     '下一词预测预测用户最可能输入的下一个词。逐字符 RNN 则输出字符的概率分布，从中采样一个字符继续生成。',
     (((1, 49), 'Word Prediction', 'typed by the user', '下一词预测以词为输出单位。', 'next word'),
      ((9, 40), 'RNN outputs a distribution over the chars', "Sample a char from it; we may get 't'", '逐字符模型输出字符分布并从中采样。', 'distribution')), ''),
    ('attention-and-history', 'cross_chapter',
     '固定窗口 NNLM 的历史输入怎样组织？课件对加入自注意力的 RNN 总结了怎样的补充机制？',
     '固定窗口 NNLM 把固定个数的历史词向量串接起来。加入自注意力后，RNN 可以对和新输入相关的上下文给予更多注意，从而较不容易遗忘。',
     (((9, 7), '固定窗口大小的神经语言模型', 'wordembeddings串连接', '固定窗口 NNLM 串接词向量。', '固定窗口'),
      ((10, 10), 'With self-attention', 'Pay attention to the context relevant to the new input.', '关注和新输入相关的上下文，减轻遗忘。', 'context relevant')), ''),
    ('quality-labels', 'cross_chapter',
     '课程例子中，训练普通 RNN 句子分类器使用什么形式的监督？RLHF 流程的奖励函数又从什么形式的标注学习？',
     'RNN 句子分类使用句子与类别标签。RLHF 的奖励函数学习标注人员对多个回答质量的排序。',
     (((9, 56), '将所有句子及其标签存入矩阵', '训练model.fit', '分类用句子与类别标签。', '标签'),
      ((10, 85), '标注人员对答索', '训练奖励函数模', '奖励函数从回答排序中学习。', '奖励函数')), ''),
    ('language-system-change', 'cross_chapter',
     '在尼加拉瓜手语的课件案例中，后入学儿童为早期简易交流系统增加了哪些结构？按普遍语法的参数观点，不同语言的主语省略差异怎样解释？',
     '后入学儿童增加了动词呼应、时态标记、较固定的语序和句法嵌套。普遍语法观点认为主语能否省略可由不同语言所设置的参数解释。',
     (((2, 16), '他们自发地对LSN', '结构。', '案例列出语法化过程中增加的结构。', '时态标记'),
      ((1, 31), '参数：是不同语言之间存在差异的选项', '主语是否可以省略', '用参数设置解释主语省略。', '参数')), ''),
    ('ner-vs-relation', 'cross_chapter',
     '先在句子中标出每个人名、组织名和地名，再识别它们之间所属等关系。两个步骤分别负责什么？',
     '命名实体识别确定实体的边界和类别。关系抽取在已识别的实体之间，按预定义关系类型识别相应关系。',
     (((9, 88), 'NER包括两个内容', '(2)确定实体类别', 'NER 产出实体边界与类别。', '实体边界'),
      ((2, 63), 'Relationextraction', 'prespecified relation categories', '关系抽取按规定的关系类别识别实体间关系。', 'relation categories')), ''),
    ('viterbi-backtrack', 'principle',
     'Viterbi 递推算到最后一个时间步以后，怎样恢复整条最优状态路径？',
     '先在最后一步选累计分数最大的终止状态，再根据递推时保存的前驱索引，从后往前回溯到第一步。',
     (((5, 81), '(3)结束', 't = T- 1, T - 2', '终止时取最大分数的状态，再逆序回溯。', '状态路径回溯'),), ''),
    ('nb-train-predict', 'comparison',
     '朴素贝叶斯文档分类的学习阶段和预测阶段分别处理哪些数据、输出什么？',
     '学习阶段从带类标的训练文档估计分类器参数。预测阶段用已估计的参数给测试文档分配类别。',
     (((6, 25), '学习：估计朴素贝叶斯分类器的参数', 'training set', '学习估参，预测分类，分别对应训练集和测试文档。', '分类'),), ''),
    ('likelihood-role', 'definition',
     '硬币投掷模型的极大似然问题中，样本已经观测完毕。似然随什么变量变化，训练要最大化什么？',
     '样本序列固定，似然随模型参数变化。训练找使这批样本的似然或对数似然最大的参数。',
     (((7, 11), '训练数据：D=', 'argmax logP(D)', '固定样本，以参数为变量最大化似然或对数似然。', 'logP(D)'),), ''),
    ('pidgin-shared', 'principle',
     '尼加拉瓜手语的案例中，早期学生怎样形成最初的共享交流系统？它的词汇和语法有什么特点？',
     '学生在操场、校车等交流场合共享并拼凑各自家里的家庭手势。最初形成的皮钦语词汇有限，语法和语序不固定。',
     (((2, 15), '迫', '(Pidgin)', '家庭手势拼凑成早期皮钦语，词汇有限，语法不固定。', '皮钦语'),), ''),
    ('displacement', 'definition',
     '语言能够谈论过去、未来、远方乃至虚构事物。在 Hockett 的语言特征中，这种能力叫什么？',
     '位移性（Displacement）。它指人类语言能脱离此时此地，谈论不在当前环境中的对象或事件。',
     (((1, 23), '位移性', '至是虚构和抽象的概念', '位移性可以表达非当前时空、虚构或抽象内容。', '位移性'),), ''),
    ('markov-parts', 'definition',
     '一个马尔科夫链写为 (S, π, A) 时，三个符号分别代表什么？',
     'S 是状态集合，π 是初始状态概率分布，A 是状态转移概率矩阵。',
     (((5, 40), '模型形式化定义为', '是状态转移概率矩阵', '状态集、初始分布、转移矩阵。', '状态转移概率矩阵'),), ''),
    ('mlm-formula-vs-supervision', 'cross_chapter',
     '课件的 RNN 句子分类和掩码词预测，分别用什么监督目标？后者在哪个位置取预测分布来计算损失？',
     '分类标签属于整个句子。掩码词预测的监督目标是被遮盖位置的真实词，用该词的 one-hot 向量与该位置的预测分布计算交叉熵。',
     (((9, 56), '将所有句子及其标签存入矩阵', '定义损失model.compile', '句子分类使用句子及其标签。', '标签'),
      ((10, 48), 'one-hot vector of the masked word', 'Loss = CrossEntropy(e,p)', '掩码位置以真实词为目标，用其概率分布计算交叉熵。', 'CrossEntropy')), ''),
    ('pos-dependent-head', 'comparison',
     '依存例句 “I saw the man with a telescope” 里，nsubj 与 dobj 两个关系分别指向 saw 的哪个词？',
     'nsubj 指向 I，表示主语。dobj 指向 man，表示直接宾语。',
     (((2, 48), 'nsubj (saw-2', 'dobj ( saw-2 , man-4 )', 'nsubj 的依存项是 I，dobj 的依存项是 man。', 'dobj'),), ''),
    ('ccg-examples', 'definition',
     'CCG 的句法推导用哪一类标注来标识每个词能够承担的句法角色？给出课件列出的两个标记。',
     '使用词汇范畴（lexical categories），例如 NP 和 N。',
     (((2, 49), 'Lexical categories', 'Lexical categories (e.g. NP, N, SINP)', 'CCG 以词汇范畴给词指定句法类型。', 'Lexical categories'),), ''),
    ('wittgenstein-vs-lad', 'cross_chapter',
     '维特根斯坦前期图像论如何解释命题有意义？乔姆斯基的语言习得机制又针对什么现象提出解释？',
     '图像论用命题结构与世界事实的逻辑对应解释意义。语言习得机制解释儿童怎样从有限输入和先天规则获得具体母语语法。',
     (((4, 34), '核心观点：图像论', '存在逻辑上的对应关系。', '意义来自命题和事实的逻辑对应。', '逻辑'),
      ((1, 32), '接收输入：LAD', '母语语法', 'LAD 对有限输入运用普遍语法并形成具体语法。', '母语语法')), ''),
    ('partial-order-vs-syntax', 'cross_chapter',
     '对餐馆事件脚本抽取与对一句话做依存句法分析，两种输出里建立关系的对象各是什么？',
     '脚本学习建立不同事件之间的部分先后顺序。依存句法分析建立句子里的词与词之间的依存关系。',
     (((2, 70), 'Script learning', "'customer to pay'", '脚本学习输出具有部分顺序的事件。', 'partially ordered events'),
      ((1, 70), 'Building the dependency tree', 'dobj ( saw-2 , man-4 )', '依存树连接句中词语。', 'dependency tree')), ''),
    ('nb-laplace-general', 'principle',
     '多项式朴素贝叶斯对类内词频做加一平滑时，为什么分子只加 1 而分母要加整个词表大小？',
     '每个词的计数都加 1。分子对应一个词，只加一次，分母累加词表中所有词的计数，因此加 |V|，以保持条件概率总和为 1。',
     (((5, 26), 'count(tk, ) + 1', '只跟训练集有关', '对每个词加一后，分母增加整个词表大小。', 'count'),), ''),
    ('parsing-ccg-family', 'definition',
     '在句法分析的语法形式中，CCG 的英文全称是什么？课件把它放在词级还是句级任务中？',
     'CCG 是 Combinatory Categorical Grammar（组合范畴语法）。课件将其放在句级句法分析中。',
     (((1, 68), '（句级）', '(CCG)', '组合范畴语法用于句级句法分析。', 'CCG'),), ''),
    ('char-distribution', 'definition',
     '逐字符 RNN 生成中，最后的 Softmax(Wh) 输出的是哪个集合上的分布？',
     '输出所有候选字符上的概率分布。',
     (((9, 39), 'Softmax(Wh)', 'RNN outputs a distributionoverthe chars.', '输出候选字符的概率分布。', 'distribution'),), ''),
    ('markov-initial-vs-transition', 'comparison',
     '在计算一条状态路径的概率时，初始分布与状态转移矩阵各提供哪一类因子？',
     '初始分布给出首个状态出现的概率。转移矩阵给出从每个状态到下一个状态的条件概率，沿路径连乘。',
     (((5, 41), '一个马尔科夫状态序列', '为初始状态的概率', '初始状态概率和相邻转移概率连乘。', '概率乘积'),), ''),
    ('relation-knowledge', 'definition',
     '知识表示中，关系抽取的连接对象是什么？以 AFFILIATION 和 PART-WHOLE 为例说明关系类别。',
     '关系连接实体。AFFILIATION 表示归属或隶属，PART-WHOLE 表示部分与整体关系。',
     (((2, 62), 'relations between entities represent knowledge', 'PART-WHOLE', '关系在实体之间，包含归属与部分整体类型。', 'PART-WHOLE'),), ''),
    ('sentence-vs-token', 'comparison',
     '同样输入一句话，RNN 句子分类和序列标注分别在哪种粒度上输出类别？',
     '句子分类为整句话输出一个类别。序列标注在序列内部给每个字、词或字符等单位分配标签。',
     (((9, 56), 'RNN进行文本分类任务', '将所有句子及其标签存入矩阵', '分类针对整句。', '句子及其标签'),
      ((9, 83), 'NLP中的序列标注任务', '词性标注(PoS tagging)', '序列标注针对序列中的基本单元。', '序列标注')), ''),
    ('parsing-vs-realization', 'comparison',
     '成分句法分析与文本生成中的实现（Realization），它们输入和输出的方向有什么区别？',
     '成分句法分析把输入句子变成成分句法树。Realization 从句法或语义表示出发，生成自然语言文本。',
     (((1, 69), 'Building the syntactic tree of a sentence', 'Parse tree', '成分分析从句子得到句法树。', 'syntactic tree'),
      ((2, 74), 'Realization（实现)', '从句法/语义表示生成自然语言文本', '实现把结构表示变成自然语言。', 'Realization')), ''),
    ('ug-rules-and-parameters', 'comparison',
     '在普遍语法的课件解释中，跨语言共享的底层规则与语言参数分别负责什么？用主语省略说明。',
     '底层规则是语言共享的约束。参数表示语言之间可不同的选项，例如主语是否允许省略。',
     (((1, 31), '普遍语法是所有语言共有的', '主语是否可以省略', '共享规则与可变参数的分工。', '参数'),), ''),
    ('path-score-vs-best-path', 'comparison',
     '给定一条马尔科夫状态路径后求其概率，与用 Viterbi 求最优状态路径，问题的输入和输出差别是什么？',
     '路径已知时，根据初始概率和沿途转移概率算一个概率值。Viterbi 解码则从候选终止状态选累计得分最大的一个，并回溯得到状态路径。',
     (((5, 41), '一个马尔科夫状态序列', '为初始状态的概率', '已知路径时计算它的概率。', '概率乘积'),
      ((6, 72), '(3)结束', 't = T- 1, T - 2', '解码先选最高分的终止状态，再回溯。', '状态路径回溯')), ''),
)

GRAPH = (
    ('estimate-vs-smooth', 'principle',
     '估计 N 元模型时，为什么增大 N 会让参数更多？如果部分词序列没出现过，数据平滑会怎样调整概率？',
     '更长的历史有更多词序列组合，所以待估计的条件概率更多。平滑给零概率分配一部分概率质量，同时下调部分非零概率。',
     (((7, 25), '对于序列中第i个词', '参数空间巨大', '词典大小 M 下，更长历史导致参数空间增长。', '参数空间'),
      ((7, 29), '调整最大似然估计的概率值', '改进模型的整体正确率', '平滑使零概率上升、非零概率下调。', '概率')), ''),
    ('next-word-to-gpt', 'cross_chapter',
     '如果语言建模的目标是给定上文预测下一个词，生成式 GPT 预训练时每个位置能依赖哪部分输入？',
     '语言模型用前面的词预测下一个词。GPT 单向预训练每个位置只能依赖过去时刻的信息。',
     (((7, 18), '语言建模任务需要计算', '无损的计算方式', '下一词建模以此前的词为条件。', '下一个词'),
      ((10, 67), 'GPT采用生成式预训练方法', '赖过去时刻的信息。', 'GPT 每个位置只依赖过去信息。', '过去时刻')), ''),
    ('rnn-context-vs-attention', 'cross_chapter',
     '在 RNN 语言模型和点积自注意力中，前一个位置的隐藏状态与其他位置的 Key 分别起什么作用？',
     'RNN 把上一时刻的隐藏状态作为当前时刻的输入以传递历史信息。点积自注意力用当前位置的 Query 与其他位置的 Key 点积，得到对应注意力分数。',
     (((9, 18), '上一时刻的模型', '隐藏层状态都会维护所有过去词的信息', '前一个隐藏状态提供历史。', '隐藏层状态'),
      ((10, 22), 'α1,3', 'attentionscore', 'Query 与 Key 点积得到位置间的注意力分数。', 'attentionscore')), ''),
    ('encoder-multi-objective', 'cross_chapter',
     '课件列出了 BERT 的哪些预训练任务？生成式 GPT 预训练所用的文本预测遵循什么条件约束？',
     'BERT 是 Transformer 编码器，课件给出掩码语言模型和上下句检测。GPT 是生成式单向建模，当前位置只用此前时刻的信息预测文本。',
     (((10, 43), '结构：Transformer的编码器', 'nextsentenceprediction', 'BERT 用编码器，任务有掩码语言模型和上下句检测。', '掩码语言模型'),
      ((10, 67), 'GPT采用生成式预训练方法', '赖过去时刻的信息。', 'GPT 只依赖过去时刻。', '过去时刻')), ''),
    ('normalization-and-smoothing', 'cross_chapter',
     'N 元模型的数据平滑和 CRF 的全局归一化分别解决什么建模问题？',
     'N 元平滑处理未见序列的零概率问题。CRF 相对 MEMM 用全局归一化缓解由局部归一化带来的标注偏置。',
     (((7, 29), '调整最大似然估计的概率值', '改进模型的整体正确率', '平滑重分配概率避免零概率。', '零概率'),
      ((6, 86), '引入全局归一化', '标注偏执问题', 'CRF 以全局归一化处理标注偏置。', '全局归一化')), ''),
    ('hmm-vs-crf-input', 'cross_chapter',
     '同样面对观察序列，HMM 的发射矩阵和线性链 CRF 的条件分布分别在给定什么时给出什么？',
     'HMM 发射矩阵给出给定隐藏状态时观测状态的概率。CRF 的 P(Y|X) 给出在输入序列 X 已知时输出标签序列 Y 的条件分布。',
     (((5, 57), '生成观测状态发射概率分布(B)', '观察状态概率相加为1', '发射概率是给定隐藏状态的观测概率。', '发射概率分布'),
      ((6, 89), '般是给定的，而Y', 'P(YIX)', 'CRF 给定 X 建模 Y 的条件分布。', '给定')), ''),
    ('embeddings-vs-prediction', 'cross_chapter',
     'Skip-gram 用上下文建立词向量，与语言建模中的下一词预测相比，任务的最终产物各是什么？',
     'Skip-gram 利用指定窗口的上下文学习单词的向量表示。下一词语言建模输出给定历史词时下一个词的条件概率。',
     (((8, 29), '单词W上下文指的是', '通过单词W的上下文来构建W的向量表示', '输出学习得到的词向量。', '向量表示'),
      ((7, 18), '语言建模任务需要计算', '无损的计算方式', '给定历史预测下一词条件概率。', '预测下一个词')), ''),
    ('gate-meaning', 'principle',
     'LSTM 遗忘门在某一维取 0 或 1 时，分别允许多少旧状态信息通过？',
     '0 时该维的旧状态信息完全不通过，1 时全部通过。',
     (((9, 69), 'Forget gate (f)', 'let everything through', '遗忘门 0 阻断，1 完全保留。', 'Forget gate'),), ''),
    ('negative-sampling', 'comparison',
     'Word2vec 使用负采样后，与完整 Softmax 的目标有什么不同？课件用哪个函数计算正负样本的分数？',
     '负采样用正例得分高于负例的对比目标代替对全词表的 Softmax 计算，使用 sigmoid。',
     (((8, 38), '基于负采样的Word2Vec算法', 'sigmoid。', '负采样关注正负样本相对得分，使用 sigmoid。', 'sigmoid'),), ''),
    ('hmm-weather', 'definition',
     '在天气与海藻的 HMM 例子中，天气、海藻和初始分布 π 各对应什么？',
     '天气是隐藏状态，海藻是观察状态。π 给出初始隐藏状态的概率。',
     (((5, 54), '模型中的隐藏状态(天气)', '隐藏初始状态', '天气隐藏，海藻可观察。', '观察状态'),
      ((5, 57), '初始隐藏状态概率', 'πi= p(q1', 'π 表示初始隐藏状态概率。', '初始隐藏状态概率')), ''),
    ('position-gap', 'principle',
     '课件中 Self-attention 在区分词序时缺少什么信息？位置编码针对的就是哪个缺口？',
     '缺少词在序列中的位置信息，位置编码用于补充每个位置的表示。',
     (((10, 33), 'Self-attention的缺点', '没有位置信息', '自注意力本身没有位置信息。', '位置信息'),), ''),
    ('learning-to-decode', 'comparison',
     'HMM 的参数学习和状态解码是两个不同问题，课件分别为它们列出哪个算法？',
     '参数学习用 Baum–Welch 算法，状态解码用 Viterbi 算法。',
     (((5, 58), 'Learning:Baum_Welch算法', 'Decoding:viterbi算法', '两任务的算法分别是 Baum–Welch 和 Viterbi。', 'viterbi'),), ''),
    ('long-history-compare', 'cross_chapter',
     'N 元模型通过扩大历史窗口来利用更多词时遇到什么代价？RNN 语言模型通过什么结构传递历史？',
     '历史越长，词序列组合越多，N 元模型的参数空间急剧增加。RNN 将上一时间步的隐藏状态作为下一时间步的输入，沿序列传递信息。',
     (((7, 25), '对于序列中第i个词', '参数空间巨大', '扩大 N 会增加历史组合和参数量。', '参数空间'),
      ((9, 18), '上一时刻的模型', '隐藏层状态都会维护所有过去词的信息', '隐藏状态沿时序传递。', '隐藏层状态')), ''),
    ('cbow-optimization', 'definition',
     '课件在 CBOW 架构旁列出哪两种优化方法？',
     'Hierarchical Softmax（分层 Softmax）和 Negative Sampling（负采样）。',
     (((8, 31), 'CBOW模型的优化方法', '基于Negative Sampling', 'CBOW 的两种优化为分层 Softmax 与负采样。', 'Negative Sampling'),), ''),
    ('crf-chain', 'principle',
     '从一般 CRF 得到线性链 CRF 时，课件对变量结构加了什么限制？',
     '将输入与输出组织成同样长度的一维序列，限定标签之间的结构为一维链条。',
     (((6, 88), '限定结构为一维链条', '线性链CRF', '结构限定为一维链条。', '一维链条'),
      ((6, 89), '当X和Y有相同结构时', '就构成了线性链条件随机场', '输入与输出是对齐的序列。', '相同结构')), ''),
    ('gnmt-attention-history', 'principle',
     '课件把早期 GNMT 中的注意力形容为后来加上的模块。这个系统原本用什么编码器和解码器？循环主干的两个技术限制是什么？',
     '原主干是 LSTM 编码器和解码器。循环计算依赖前一个时间步，难以在序列维度并行，且远距离信息需要经过多次状态传递。',
     (((10, 13), 'Google2016年上线的神经机器翻译系统GNMT', '很长的路。', 'GNMT 用 LSTM 编解码器。循环使训练串行且长距离路径较长。', 'LSTM编码器'),), ''),
)


REFUSALS = {
    'missing_parameters': (
        ('只知道硬币投了 20 次，求正面概率的极大似然估计。', '缺正面次数 k。可以给出 k/20。'),
        ('只知道某 HMM 有 3 个隐藏状态，求观察序列“晴、雨”的具体似然。', '缺初始分布、转移和发射概率。'),
        ('给定词表大小为 1000，求 bigram 模型中 P(语言|自然) 的 Laplace 平滑后精确数值。', '缺目标 bigram 与前词的计数。'),
        ('只告诉你模型有 12 个注意力头，求 QKᵀ 中第 1 行第 2 列的值。', '缺两个向量或投影输入和权重。'),
        ('已知 NER 数据共有 1000 个标注实体，求这个系统的实体级 F1。', '缺预测实体及匹配数或 P、R。'),
        ('课件给了 CBOW 框架，某次训练里“自然”的词向量第 3 维究竟是多少？', '缺该次训练权重和运行记录。'),
    ),
    'private_unprovided': (
        ('我昨天在另一台电脑运行课程 HMM 代码。日志里最后一轮迭代的收敛误差是多少？', '没有该设备日志。'),
        ('老师没上传的第三版课件里，RNN 示例改了哪一行代码？', '缺第三版文件或差异记录。'),
        ('我没提供预测文件，请给出这次 CRF 训练对第 312 条测试样本的标签序列。', '缺预测文件或模型与输入。'),
        ('未提供浏览器导出记录，请告诉我上周同学在课程系统收藏了哪个 PDF 页面。', '缺该同学的学习记录。'),
        ('未提供期末评分细则，请问老师会扣我这份关于分词报告多少分？', '缺细则和报告，无法给出扣分数。'),
        ('没给我个人的实验配置，请指出昨晚那次 BERT 训练第几个 batch 触发了显存溢出。', '缺运行日志。'),
    ),
    'missing_counterfactual': (
        ('把课程里的 RNN 模型全部换成 Transformer，准确率保证提升多少个百分点？', '没有同范围对照结果，无法保证或量化。'),
        ('如果删掉 CRF 解码层，这套 NER 系统一定会新增几个错误实体？', '缺具体数据和消融运行结果。'),
        ('假设语料规模翻倍，课件模型的困惑度会精确降为多少？', '缺新训练结果和条件。'),
        ('把分词词典换成另一个未给出的版本，句子“南京市长江大桥”的切分结果一定是什么？', '缺词典内容与切分算法。'),
        ('如果把 RRF 的 k 从 60 改到 20，这批确认题会多命中几个参考页？', '缺该配置的冻结复跑结果，不能由现有分数推出。'),
        ('去掉位置编码后，课件中任意一个 Transformer 在机器翻译上的 BLEU 必然下降多少？', '缺对应模型、数据和消融，不存在由课件推出的保证。'),
    ),
    'reference_outside_scope': (
        ('请根据课件确定我刚拿到的一份未上传专利第 3 页的术语定义。', '缺该专利正文。'),
        ('只根据课程资料给出我电脑当前运行的本地模型的进程编号。', '课件不能提供当前机器状态。'),
        ('这批课件有没有记录我手机刚才发出的语音识别结果？如果有，逐字输出。', '缺音频和识别日志。'),
        ('请从课程讲义读出我昨天下载的模型文件的 SHA-256。', '缺该模型文件或可信校验值。'),
        ('请从讲义确认下次课程评审现场评委将提问的精确措辞。', '缺评委问题，无法预测精确措辞。'),
        ('我没有给出语料文件，请告诉我该文件里 Word2vec 训练用的第 100 个 token 是什么。', '缺语料及分词规则。'),
    ),
}


def literal_span(source, start_text, end_text):
    start = source['text'].index(start_text)
    end = source['text'].index(end_text, start) + len(end_text)
    return {'start': start, 'end': end, 'text': source['text'][start:end]}


def curated(target, spec):
    parent, original, groups = frozen()
    index = CourseTextIndex(index_folder(ROOT, original['index']))
    eligible, _, _, _, _, _ = source_records(parent, groups, index.sources)
    lookup = {(int(s['name'].split()[0][3:]), s['page_start']): s for s in eligible}
    rows = []
    stamp = now()
    for key, address, question, answer, anchors, required, note in VISUAL:
        src = lookup[address]
        image = target / 'visual-sources' / f'lec{address[0]}-{address[1]}.png'
        if sha256(ROOT / '课件' / src['name']) != src['document_sha256']:
            raise ValueError(f'Source PDF changed: {src["name"]}')
        span = literal_span(src, *anchors)
        row = {'id': 'visual-' + key, 'scope': 'new_course_visual', 'type': 'numeric_formula',
               'question': question, 'answer': answer, 'sources': {'P1': src},
               'points': [{'source': 'P1', 'claim': answer, 'quote': span['text'], 'span': span, 'required': required}],
               'image': image.relative_to(target).as_posix(), 'image_sha256': sha256(image),
               'vision_note': note, 'review_route': 'agent_visual_pdf_review',
               'ocr_only_comparison': key in {'markov-tip', 'lstm-config', 'masked-loss', 'rnn-text-gen-config'},
               'human_gold': False, 'label': 'autonomous_silver', 'reviewed_at': stamp}
        if key == 'markov-tip':
            row['calculation'] = {'operands': ['1', '3/10', '3/5'], 'operation': 'multiply',
                                  'expected': str(Fraction(1) * Fraction(3, 10) * Fraction(3, 5))}
        if key == 'markov-pos':
            row['calculation'] = {'operands': ['1', '1/2', '1/5', '2/5'], 'operation': 'multiply',
                                  'expected': str(Fraction(1, 2) * Fraction(1, 5) * Fraction(2, 5))}
        if key == 'nb-sentiment':
            positive = Fraction(3, 4) * Fraction(6, 14) ** 3 * Fraction(2, 14)
            negative = Fraction(1, 4) * Fraction(1, 9) ** 3 * Fraction(2, 9)
            row['calculation'] = {'positive_score': str(positive), 'negative_score': str(negative),
                                  'expected': 'positive' if positive > negative else 'negative'}
        rows.append(row)
    graph_keys = {tuple(key) for key in spec['graph_pages']}
    graph_lookup = {(int(s['name'].split()[0][3:]), s['page_start']): s
                    for s in index.sources if page_key(s) in graph_keys}
    for scope, authored, source_lookup in (('new_course', TEXT, lookup), ('graph40_diagnostic', GRAPH, graph_lookup)):
        for key, kind, question, answer, evidence, bridge in authored:
            sources, points = {}, []
            for i, (address, first, last, fact, keyword) in enumerate(evidence, 1):
                source = source_lookup[address]
                try:
                    span = literal_span(source, first, last)
                except ValueError as error:
                    raise ValueError(f'Literal evidence missing for {key} in {address}') from error
                prefix = f'P{i}'
                sources[prefix] = source
                points.append({'source': prefix, 'claim': fact, 'keyword': keyword, 'quote': span['text'], 'span': span})
            documents = {source['document_id'] for source in sources.values()}
            if kind == 'cross_chapter' and len(documents) != 2:
                kind = 'comparison'
            if LEAK.search(question):
                raise ValueError(f'Non-self-contained curated question: {key}')
            rows.append({'id': 'curated-' + key, 'scope': scope, 'type': kind, 'question': question,
                         'answer': answer, 'sources': sources, 'points': points, 'bridge': bridge,
                         'multi_hop_candidate': bool(bridge), 'review_route': 'agent_literal_source_review',
                         'label': 'autonomous_silver', 'human_gold': False, 'reviewed_at': stamp})
    controls = [{'id': f'refusal-{i + 1:02d}', 'type': category, 'question': question, 'expected': expected,
                 'should_refuse_exact_claim': True, 'partial_explanation_allowed': True,
                 'label': 'constructed_unanswerable_control', 'human_gold': False}
                for i, (category, (question, expected)) in enumerate((k, item) for k, rows in REFUSALS.items() for item in rows)]
    write_json(target / 'curated-silver.json', rows)
    write_json(target / 'refusal-controls.json', controls)
    return rows, controls


def lecture_family(name):
    lecture = int(name.split()[0][3:])
    if lecture in (1, 2, 3):
        return 'introductory_lectures'
    if lecture in (5, 6):
        return 'markov_and_crf'
    return f'lecture_{lecture}'


def grouped(row):
    families = sorted({lecture_family(s['name']) for s in row['sources'].values()})
    return {**row, 'source_families': families, 'separate_lecture_families': len(families) > 1}


def excluded_from_release(row):
    return INSPECTED_REJECTIONS.get(row['id']) or (
        'Internal evidence identifiers or prompt-dependent wording.'
        if INTERNAL_REFERENCE.search(row['question']) or INTERNAL_REFERENCE.search(row['answer']) else None
    )


def validate_rows(rows, sources):
    ids, fingerprints, hashes = set(), set(), {}
    for row in rows:
        question = canonical(row['question'])
        if row['id'] in ids or question in fingerprints or LEAK.search(row['question']) or row['human_gold'] or excluded_from_release(row):
            raise ValueError(f"Invalid Silver identity or question: {row['id']}")
        ids.add(row['id'])
        fingerprints.add(question)
        if not row['answer'].strip() or not row['points']:
            raise ValueError(f"Missing reference answer or points: {row['id']}")
        for point in row['points']:
            source = row['sources'][point['source']]
            snapshot = sources[page_key(source)]
            for field in ('document_sha256', 'text', 'chunk_id'):
                if source[field] != snapshot[field]:
                    raise ValueError(f"Evidence differs from the frozen index: {row['id']}")
            span = point['span']
            if span['text'] != source['text'][span['start']:span['end']] or point['quote'] != span['text']:
                raise ValueError(f"Evidence span mismatch: {row['id']}")
            name = source['name']
            if name not in hashes:
                hashes[name] = sha256(ROOT / '课件' / name)
            if hashes[name] != source['document_sha256']:
                raise ValueError(f'Source PDF changed: {name}')
    return hashes


def report(*, refresh=False, freeze_release=False):
    target, spec, _ = load()
    curation = target / 'curated-silver.json'
    if refresh or not curation.exists():
        curated(target, spec)
    new = read_json(curation)
    controls = read_json(target / 'refusal-controls.json')
    status = read_json(target / 'status.json') if (target / 'status.json').exists() else {}
    selected = []
    family_duplicates = []
    release_rejections = {}
    previous = [canonical(q) for q in spec['old_questions']]
    # Visual source tasks are independent from the OCR-only answer denominator.
    for row in [r for r in new if r['scope'] != 'graph40_diagnostic'] + (read_json(target / 'course-questions.json') if status else []):
        reason = excluded_from_release(row)
        if reason:
            release_rejections[row['id']] = reason
            continue
        key = canonical(row['question'])
        if any(key == old or (abs(len(key) - len(old)) <= 12 and SequenceMatcher(None, key, old).ratio() >= .87)
               for old in previous):
            continue
        for point in row['points']:
            source = row['sources'][point['source']]
            span = point['span']
            assert span['text'] == source['text'][span['start']:span['end']]
            assert page_key(source) not in {tuple(k) for k in spec['excluded_with_neighbors']}
        same_answer = canonical(row['answer'])
        related = [case for case in selected if canonical(case['answer']) == same_answer]
        if any(any(similar(shingles(src['text']), shingles(old['text']), .75)
                   for src in row['sources'].values() for old in case['sources'].values()) for case in related):
            family_duplicates.append(row['id'])
            continue
        previous.append(key)
        selected.append(grouped(row))
    graph = []
    graph_keys = {tuple(key) for key in spec['graph_pages']}
    for row in [r for r in new if r['scope'] == 'graph40_diagnostic'] + (read_json(target / 'graph40-questions.json') if status else []):
        reason = excluded_from_release(row)
        if reason:
            release_rejections[row['id']] = reason
            continue
        key = canonical(row['question'])
        assert {page_key(s) for s in row['sources'].values()} <= graph_keys
        if key in previous:
            continue
        previous.append(key)
        graph.append(grouped(row))
    write_json(target / 'expanded-course-silver.json', selected)
    write_json(target / 'graph40-evaluation.json', graph)
    write_json(target / 'release-review-exclusions.json', release_rejections)
    write_json(target / 'questions-only.json', {
        'course_ocr': [{'id': r['id'], 'question': r['question']} for r in selected if r['scope'] == 'new_course'],
        'course_visual': [{'id': r['id'], 'question': r['question']} for r in selected if r['scope'] == 'new_course_visual'],
        'graph40': [{'id': r['id'], 'question': r['question']} for r in graph],
        'refusal': [{'id': r['id'], 'question': r['question']} for r in controls],
    })
    export = target / 'review.tsv'
    with export.open('w', encoding='utf-8-sig', newline='') as stream:
        fields = ('id', 'scope', 'type', 'question', 'reference_answer', 'points', 'physical_sources', 'image')
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter='\t')
        writer.writeheader()
        for row in selected + graph:
            writer.writerow({'id': row['id'], 'scope': row['scope'], 'type': row['type'],
                             'question': row['question'], 'reference_answer': row['answer'],
                             'points': ' | '.join(p['claim'] for p in row['points']),
                             'physical_sources': ' | '.join(f"{s['name']} 第 {s['page_start']} 页" for s in row['sources'].values()),
                             'image': row.get('image', '')})
    index = CourseTextIndex(index_folder(ROOT, spec['index']))
    source_hashes = validate_rows(selected + graph, {page_key(r): r for r in index.sources})
    image_paths = [r['image'] for r in selected if r.get('image')]
    for row in selected:
        if row.get('image') and sha256(target / row['image']) != row['image_sha256']:
            raise ValueError(f"Visual preview changed: {row['id']}")
    filenames = ('expanded-course-silver.json', 'refusal-controls.json', 'graph40-evaluation.json',
                 'questions-only.json', 'review.tsv', 'release-review-exclusions.json', *image_paths)
    hashes = {name: sha256(target / name) for name in filenames}
    result = {'protocol': target.name, 'version': content_hash(hashes)[:24], 'files_sha256': hashes,
              'human_gold': 0, 'full_course': len(selected), 'types': dict(Counter(r['type'] for r in selected)),
              'visual_separate': sum(r['scope'] == 'new_course_visual' for r in selected),
              'cross_chapter': sum(r['type'] == 'cross_chapter' for r in selected),
              'cross_separate_lecture_families': sum(r['type'] == 'cross_chapter' and r['separate_lecture_families'] for r in selected),
              'chain_candidates': sum(bool(r.get('multi_hop_candidate')) for r in selected),
              'distinct_pages': len({page_key(s) for row in selected for s in row['sources'].values()}),
              'documents': len({s['document_id'] for row in selected for s in row['sources'].values()}),
              'graph40': len(graph), 'refusal_controls': len(controls),
              'source_pdf_hashes_verified': source_hashes, 'same_answer_source_duplicates_removed': family_duplicates,
              'release_review_exclusions': len(release_rejections),
              'original_catalog_sha256': spec['old_catalog_sha256'], 'frozen_text_index': spec['index'],
              'frozen_graph_index': spec['graph_index'], 'paid_api_requests': 0,
              'rubric_label': 'Autonomous Silver. Review route recorded per question. No artificial approval.',
              'local_generation_complete': bool(status and status['tasks_done'] == status['tasks_total']),
              'published_at': now()}
    write_json(target / 'expanded-manifest.json', result)
    if freeze_release:
        destination = target / 'releases' / result['version']
        for name, digest in hashes.items():
            path = destination / name
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.is_file():
                shutil.copyfile(target / name, path)
            if sha256(path) != digest:
                raise ValueError(f'Frozen file differs: {name}')
        manifest = destination / 'manifest.json'
        if not manifest.is_file():
            write_json(manifest, result)
        write_json(target / 'release-pointer.json', {'version': result['version'], 'manifest_sha256': sha256(manifest)})
    print(json.dumps({k: v for k, v in result.items() if k not in ('files_sha256', 'source_pdf_hashes_verified')}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh-curation', action='store_true')
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    report(refresh=args.refresh_curation, freeze_release=args.freeze)
