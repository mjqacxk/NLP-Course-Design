"""Record the assistant's completed source reading; execution is not a new review."""
import argparse
import json
from pathlib import Path

from backend.atomic_io import write_json
from backend.course_graph_build import match_vocabulary
from backend.course_graph_publish import apply_editorial_vocabulary
from backend.course_text_index import read_json
from backend.source_focus import locate_excerpt, normalized_positions
from backend.store import now
from research.paper_protocol import content_hash

UPDATES = [
    {'id': 'word', 'label': '词（Word）', 'aliases': ['Word', 'Words', '单词', '词（word）']},
    {'id': 'morpheme', 'aliases': ['词素']},
    {'id': 'summarization', 'aliases': ['Summarization']},
    {'id': 'hidden-state', 'aliases': ['隐藏层状态']},
    {'id': 'fnn', 'aliases': ['全连接网络']},
    {'id': 'cbow', 'aliases': ['KCBOW模型'], 'normalization_note': '第8讲物理37页原图为CBOW模型，OCR混入标题行前缀K；保留原文并归一。'},
    {'id': 'cell-state', 'aliases': ['传送带'], 'normalization_note': '第9讲物理65页原图用传送带比喻细胞状态C，已核对状态通路。'},
    {'id': 'classification', 'aliases': ['token for classification'], 'normalization_note': '兼容第10讲52页英语单词间空格丢失的OCR，CLS用于分类。'},
    {'id': 'knowledge-representation', 'aliases': ['知识图谱表示']},
    {'id': 'knowledge-reasoning', 'aliases': ['知识图谱推理']},
    {'id': 'markov-assumption', 'aliases': ['马科夫假设']},
    {'id': 'cooccurrence', 'label': '共现统计', 'aliases': ['Co-occurrence probabilities']},
    {'id': 'mlm', 'aliases': ['Mask LM', 'Masked LM', 'MaskLM']},
    {'id': 'chinese-segmentation', 'aliases': ['中文切分', 'Chinese Word Segmentation', 'CWS']},
    {'id': 'query', 'aliases': ['Queries', 'qi'], 'normalization_note': 'qi仅在注意力页映射为查询向量；普通检索query不合并。第10讲物理26页已核对原图。'},
    {'id': 'key', 'aliases': ['Key', 'Keys', 'ki'], 'normalization_note': '注意力语境中的ki为键向量，已核对第10讲物理26页原图。'},
    {'id': 'value', 'aliases': ['Value', 'Values', 'vi'], 'normalization_note': '注意力语境中的vi为值向量，已核对第10讲物理26页原图。'},
    {'id': 'bert', 'aliases': ['DDDT描型', 'DLDT描型', 'DLDT蜡刑'], 'normalization_note': '特殊字体导致模型标题OCR失真；按第10讲物理50、52、55、61页原图及训练任务归一。'},
    {'id': 'rnn-lm', 'aliases': ['循环神经网络语言模型']},
    {'id': 'ontology', 'replace_aliases': ['本体', 'Ontology']},
    {'id': 'kgqa', 'aliases': ['图谱问答']},
    {'id': 'reward-model', 'aliases': ['RM model']},
    {'id': 'sentence', 'label': '句子', 'type': 'data', 'aliases': ['句子', 'Sentence', 'Sentences']},
    {'id': 'character-sequence', 'label': '字序列', 'type': 'data', 'aliases': ['字序列', '字符序列']},
    {'id': 'word-sequence', 'label': '词序列', 'type': 'data', 'aliases': ['词序列', '单词序列']},
    {'id': 'standard-form', 'label': '词的标准形式', 'type': 'concept', 'aliases': ['标准形式']},
    {'id': 'stem', 'label': '词干', 'type': 'concept', 'aliases': ['词干', 'Stem']},
    {'id': 'recursion', 'label': '递归性', 'type': 'concept', 'aliases': ['递归性', 'Recursion']},
    {'id': 'classifier', 'label': '分类模型', 'type': 'model', 'aliases': ['分类模型', '分类器', 'Classifier', '解决分类任务的模型']},
    {'id': 'optimal-substructure', 'label': '最优子结构', 'type': 'concept', 'aliases': ['最优子结构', 'Optimal Substructure']},
    {'id': 'overlapping-subproblems', 'label': '重叠子问题', 'type': 'concept', 'aliases': ['重叠子问题', 'Overlapping Subproblems']},
    {'id': 'distant-information', 'label': '远距离信息', 'type': 'data', 'aliases': ['远距离信息', '长距离信息', '过去的信息']},
    {'id': 'data-size', 'label': '训练数据规模', 'type': 'concept', 'aliases': ['数据大小', '数据规模', 'Dataset Size']},
    {'id': 'gpt-assistant-training', 'label': 'GPT助手训练流程', 'type': 'method', 'aliases': ['GPT Assistant training pipeline']},
    {'id': 'reward-modeling', 'label': '奖励建模', 'type': 'task', 'aliases': ['Reward Modeling', '奖励建模']},
    {'id': 'chatgpt', 'label': 'ChatGPT', 'type': 'artifact', 'aliases': ['ChatGPT']},
    {'id': 'language-kg', 'label': '语言知识图谱', 'type': 'concept', 'aliases': ['语言知识图谱']},
    {'id': 'commonsense-kg', 'label': '常识知识图谱', 'type': 'concept', 'aliases': ['常识知识图谱']},
    {'id': 'owl', 'label': 'OWL本体语言', 'type': 'method', 'aliases': ['OWL', 'OWL本体语言']},
    {'id': 'graph-construction', 'label': '图谱构建', 'type': 'task', 'aliases': ['图谱构建', '知识图谱构建']},
]

# lecture, physical page, subject, predicate, object, source-specific adjudication.
FACTS = [
    (1, 50, 'nlp', 'has_application', 'retrieval', '页标题为NLP行业应用，条目为Information Retrieval，方向从领域指向应用。'),
    (1, 52, 'nlp', 'has_application', 'summarization', '行业应用页明确介绍Summarization，普通query不作注意力查询向量。'),
    (1, 53, 'nlp', 'has_application', 'qa', '行业应用页以Question answering与Watson示例说明问答。'),
    (1, 54, 'nlp', 'has_application', 'ie', 'NLP行业应用页直接列出Information Extraction。'),
    (1, 56, 'nlp', 'has_application', 'mt', 'NLP行业应用页直接列出Machine Translation。'),
    (1, 70, 'nlp', 'has_task', 'parsing', '页标题为NLP基础任务：句法分析。'),
    (1, 70, 'dependency', 'is_a', 'parsing', '句法分析页明确以Dependency Parsing与依存树举例。'),
    (1, 85, 'relation-extraction', 'is_a', 'ie', '信息抽取任务页的子标题是关系抽取，不反转为信息抽取属于关系抽取。'),
    (1, 93, 'sentiment', 'is_a', 'classification', '情感分析表以positive/negative为分类输出，明确标作Sentiment classification。'),
    (1, 103, 'nlp', 'uses', 'phonetics', '原文NLP结合了现代语音学等层次知识。'),
    (1, 103, 'nlp', 'uses', 'phonology', '原文列出音系学为NLP结合的语言学知识。'),
    (1, 103, 'nlp', 'uses', 'morphology', '原文列出词法学，词表按Morphology归一到形态学。'),
    (1, 103, 'nlp', 'uses', 'syntax', '原文列出句法学。'),
    (1, 103, 'nlp', 'uses', 'semantics', '原文列出语义学。'),
    (1, 103, 'nlp', 'uses', 'pragmatics', '原文列出语用学。'),
    (1, 105, 'morphology', 'studies', 'word', '原文词法学Morphology研究词word的构成问题。'),
    (1, 105, 'morpheme', 'part_of', 'word', '原文词素是构成词的要素。'),
    (1, 108, 'pragmatics', 'studies', 'context', '语用学定义明确研究上下文语境对语义理解的影响。'),
    (1, 108, 'pragmatics', 'studies', 'semantics', '定义明确讨论语境对语义理解的影响。'),
    (1, 111, 'natural-language', 'has_property', 'ambiguity', '原句歧义是自然语言中的普遍现象；歧义不属于自然语言这个类型。'),
    (1, 25, 'natural-language', 'has_property', 'recursion', '自然语言页将递归性说明为人类语言能产性的底层机制。'),
    (1, 123, 'rules', 'used_for', 'nlp', '原文基于规则的方法引入语言学知识以完成自然语言处理任务。'),
    (1, 123, 'rules', 'uses', 'linguistics', '规则方法通过规则引入语言学知识，语言学不是该方法的应用任务。'),
    (1, 124, 'rules', 'used_for', 'mt', '课件直接为机器翻译构造IF/THEN规则。'),
    (4, 6, 'simple-word', 'is_a', 'word', '原文只包含一个语素的词称为单纯词。'),
    (4, 6, 'compound-word', 'is_a', 'word', '原文包含多个语素的词称为合成词，OCR写作合成语。'),
    (4, 6, 'morpheme', 'part_of', 'compound-word', '合成词由多个语素构成；不把合成词判作语素。'),
    (4, 7, 'morphology', 'studies', 'word', '形态学研究单词内部结构及构成方式。'),
    (4, 8, 'morphology', 'studies', 'inflection', '形态学页的英语词形变换表明确列出屈折。'),
    (4, 8, 'morphology', 'studies', 'derivation', '词形变换表明确列出派生，与未登录词不是同一概念。'),
    (4, 11, 'normalization', 'takes_input', 'word', '定义为将单词或词形转化为标准形式。'),
    (4, 11, 'normalization', 'outputs', 'standard-form', '定义直接说明输出标准形式。'),
    (4, 12, 'tokenization', 'takes_input', 'sentence', '将句子切分成单词序列。'),
    (4, 12, 'tokenization', 'outputs', 'word-sequence', '词语切分定义明确产生单词序列。'),
    (4, 12, 'chinese-segmentation', 'is_a', 'tokenization', '同页比较英语与中文切分，均为词语切分。'),
    (4, 13, 'lemmatization', 'is_a', 'normalization', '词语规范化页以词形还原作为子方法，避免沿用词根与词元的简化混称。'),
    (4, 14, 'stemming', 'is_a', 'normalization', '词语规范化页提出词干提取方法。'),
    (4, 14, 'stemming', 'outputs', 'stem', '原文目标是将具有词性变化的词语还原为词干。'),
    (4, 16, 'chinese-segmentation', 'takes_input', 'character-sequence', '中文分词定义的输入为连续字序列。'),
    (4, 16, 'chinese-segmentation', 'outputs', 'word-sequence', '中文分词定义的输出为对应词序列。'),
    (4, 17, 'chinese-segmentation', 'faces_problem', 'ambiguity', '课件明确列出歧义切分这一困难。'),
    (4, 17, 'chinese-segmentation', 'faces_problem', 'oov', '课件明确列出未登录词识别这一困难。'),
    (4, 21, 'dictionary-segmentation', 'used_for', 'chinese-segmentation', '常见中文分词方法列表直接列出基于词典的方法。'),
    (4, 21, 'dictionary-segmentation', 'faces_problem', 'oov', '课件说明未登录词会影响词典分词效果，不是词典分词缓解未登录词。'),
    (4, 26, 'bpe', 'used_for', 'tokenization', '英语Tokenizer章节以BPE字节对编码为分词算法。'),
    (4, 28, 'wordpiece', 'used_for', 'tokenization', '同一Tokenizer章节介绍WordPiece分词算法。'),
    (4, 28, 'bpe', 'contrasts_with', 'wordpiece', '原页以比较维度对照BPE与WordPiece合并依据。'),
    (6, 12, 'soft-model', 'outputs', 'probability', '原句软模型输出概率。'),
    (6, 12, 'generative', 'is_a', 'soft-model', '软模型分类明确列出概率生成模型。'),
    (6, 18, 'naive-bayes', 'is_a', 'generative', '原文称NB是一个生成式机器学习分类模型。'),
    (6, 18, 'naive-bayes', 'is_a', 'classifier', '原文NB分类器是基于朴素贝叶斯理论的分类器。'),
    (6, 18, 'naive-bayes', 'uses', 'bayes', '同页给出贝叶斯公式与NB分类概率。'),
    (6, 18, 'naive-bayes', 'used_for', 'text-classification', '原句NB用于文本分类。'),
    (6, 40, 'markov', 'requires', 'markov-assumption', '马尔科夫模型定义明确满足齐次马尔科夫假设。'),
    (6, 40, 'markov', 'uses', 'initial-state', '形式化定义列出初始状态概率参数。'),
    (6, 40, 'markov', 'uses', 'transition', '形式化定义列出状态转移概率矩阵。'),
    (6, 56, 'hmm', 'uses', 'hidden-state', 'HMM五要素明确Q为隐藏序列。'),
    (6, 56, 'hmm', 'uses', 'observation', 'HMM五要素明确O为观测序列。'),
    (6, 56, 'hmm', 'uses', 'transition', 'HMM五要素明确隐藏状态转移概率矩阵A。'),
    (6, 60, 'hmm', 'trained_by', 'baum-welch', 'HMM参数估计学习问题的解决方法明确为Baum-Welch。'),
    (6, 61, 'hmm', 'uses', 'viterbi', 'HMM解码预测问题的解决方法明确为Viterbi算法。'),
    (6, 61, 'viterbi', 'used_for', 'decoding', 'Viterbi解决本页的解码预测问题。'),
    (6, 61, 'hmm', 'used_for', 'chinese-segmentation', '解码页直接给出中文分词作为例子。'),
    (6, 65, 'dynamic-programming', 'has_property', 'optimal-substructure', '原文列出动态规划的两个关键性质之一最优子结构。'),
    (6, 65, 'dynamic-programming', 'has_property', 'overlapping-subproblems', '原文列出动态规划的另一个关键性质重叠子问题。'),
    (6, 87, 'crf', 'is_a', 'random-field', '条件随机场模型页介绍随机场概念，以条件模型限定该类结构。'),
    (6, 87, 'crf', 'used_for', 'pos-tagging', '课件在条件随机场页使用句子词性标注说明随机场。'),
    (7, 20, 'statistical-lm', 'is_a', 'lm', '统计语言模型概述以语言模型统计方法为定义对象。'),
    (7, 20, 'lm', 'takes_input', 'word-sequence', '原文语言模型计算句子或词序列的概率。'),
    (7, 20, 'lm', 'outputs', 'probability', '原文明确模型计算给定词序列的概率。'),
    (7, 20, 'lm', 'predicts', 'word', '另一表述是在上文条件下预测下一个单词的概率。'),
    (7, 27, 'ngram', 'is_a', 'lm', '原文在有限历史假设下将该语言模型称为n-gram模型。'),
    (7, 27, 'ngram', 'requires', 'markov-assumption', '原文使用马科夫假设限制到前n-1个词。'),
    (7, 36, 'laplace', 'mitigates', 'sparsity', '解决稀疏性的方法列表含add-one smoothing，即加一平滑。'),
    (7, 36, 'backoff', 'mitigates', 'sparsity', '同一稀疏性解决列表列出back-off，且说明低阶近似高阶的方向。'),
    (7, 36, 'good-turing', 'mitigates', 'sparsity', '稀疏性解决列表明确Good-Turing平滑。'),
    (7, 37, 'unigram', 'is_a', 'lm', '页标题明确Unigram语言模型。'),
    (7, 44, 'lm', 'is_a', 'generative', '原文语言模型增量生成每一个词，因此是生成模型。'),
    (7, 60, 'nnlm', 'is_a', 'lm', 'NNLM模型页将语言模型建模为训练测试过程中的拟合函数。'),
    (7, 60, 'nnlm', 'contrasts_with', 'ngram', '页中明确对比N-gram匹配计数存储查找与NNLM拟合函数。'),
    (7, 63, 'nnlm', 'uses', 'softmax', 'NNLM架构图输出概率明示softmax。'),
    (7, 63, 'nnlm', 'uses', 'tanh', 'NNLM架构图隐藏层明示tanh。'),
    (7, 63, 'nnlm', 'takes_input', 'context', 'NNLM架构的条件概率与输入窗口明确依赖context。'),
    (8, 25, 'word2vec', 'outputs', 'word-vector', '分布式词向量页明确用word2vec模型学习这些向量。'),
    (8, 25, 'word-vector', 'is_a', 'distributed', '原文将分布式词向量对应distributed representation。'),
    (8, 26, 'word-vector', 'uses', 'context', '原文词嵌入根据上下文词学习以包含语义信息。'),
    (8, 27, 'glove', 'outputs', 'word-vector', '获得word embedding的方法列表明确包括GloVe。'),
    (8, 27, 'cbow', 'is_a', 'word2vec', '同页将CBOW和skip-gram列为Word2vec的两种结构。'),
    (8, 27, 'skipgram', 'is_a', 'word2vec', '同页将skip-gram列为Word2vec结构。'),
    (8, 29, 'word2vec', 'uses', 'context', 'Word2vec基本思想明确通过单词的上下文构建向量表示。'),
    (8, 37, 'cbow', 'uses', 'hierarchical-softmax', '课件这一CBOW实现明确基于Hierarchical Softmax，不声称所有CBOW都必须采用它。'),
    (8, 37, 'word2vec', 'uses', 'hierarchical-softmax', 'Word2vec模型页展示基于层次Softmax的实现。'),
    (8, 41, 'glove', 'uses', 'cooccurrence', 'GloVe页明确引入与第三个词共现的概率比值统计。'),
    (9, 18, 'rnn', 'takes_input', 'hidden-state', '原文上一时刻隐藏层状态作为当前时刻模型的输入。'),
    (9, 18, 'rnn-lm', 'uses', 'rnn', '原文介绍循环神经网络语言模型的循环结构及隐藏状态。'),
    (9, 18, 'rnn-lm', 'is_a', 'lm', '循环神经网络语言模型是语言模型的具体实现。'),
    (9, 33, 'pretraining', 'followed_by', 'finetuning', '原文先预训练，再为下游任务微调，图中亦标出两阶段。'),
    (9, 33, 'finetuning', 'used_for', 'downstream', '原文应用预训练模型到下游任务时使用微调。'),
    (9, 35, 'elmo', 'uses', 'encoder', '原文ELMo使用两个独立编码器进行前向和后向语言建模。'),
    (9, 35, 'elmo', 'uses', 'lstm', '原文ELMo取正向与反向LSTM输出预测词。'),
    (9, 35, 'elmo', 'outputs', 'word-vector', '页中将ELMo说明为动态词向量算法。'),
    (9, 63, 'rnn', 'faces_problem', 'vanishing', '页中直接说明RNN梯度消失问题。'),
    (9, 63, 'lstm', 'mitigates', 'vanishing', '以LSTM结构接收历史信息缓解前述困难，不表述为彻底消除梯度问题。'),
    (9, 63, 'lstm', 'retains', 'distant-information', '原文LSTM也可以保留远距离信息。'),
    (9, 65, 'cell-state', 'part_of', 'lstm', '课件把LSTM上的细胞状态比喻为传递过去信息的传送带。'),
    (9, 69, 'lstm', 'contrasts_with', 'rnn', '页内明确标题RNN VS.LSTM。'),
    (9, 69, 'forget-gate', 'part_of', 'lstm', 'LSTM结构页标出Forget gate及0/1通过含义。'),
    (9, 70, 'input-gate', 'part_of', 'lstm', 'LSTM结构页标出Input gate，候选记忆不另算门。'),
    (9, 74, 'output-gate', 'part_of', 'lstm', 'LSTM结构页标出Output gate。'),
    (9, 70, 'input-gate', 'controls_write', 'cell-state', '原文输入门决定传送带中哪些值需要更新。'),
    (9, 74, 'output-gate', 'controls_output', 'cell-state', '原文输出门决定哪些细胞状态信息流向隐藏输出。'),
    (9, 85, 'ner', 'outputs', 'entity', 'NER定义明确识别文本中的人名、地名、机构名等实体。'),
    (9, 89, 'bilstm-crf', 'used_for', 'ner', '页标题明确BLSTM-CRF命名实体识别。'),
    (9, 89, 'bilstm', 'part_of', 'bilstm-crf', '复合模型名称及框架将双向LSTM与CRF组合。'),
    (9, 89, 'crf', 'part_of', 'bilstm-crf', '同页标出CRF作为标签解码器选项，复合名称明确使用CRF。'),
    (9, 89, 'crf', 'used_for', 'ner', 'NER通用框架明确将CRF列为标签解码方法。'),
    (9, 89, 'ner', 'uses', 'word-vector', '通用NER框架的输入表示层包含预训练word embedding。'),
    (10, 13, 'transformer', 'uses', 'self-attention', '原文介绍不用RNN、以自注意力完成序列内部建模。'),
    (10, 14, 'self-attention', 'is_a', 'attention', '页中将自注意力作为注意力机制的变体介绍。'),
    (10, 18, 'transformer', 'uses', 'fnn', '原页明确Self-attention加全连接网络构成Transformer。'),
    (10, 22, 'self-attention', 'uses', 'query', '图中明示query向量与q1相关计算。'),
    (10, 22, 'self-attention', 'uses', 'key', '图中明示key与k2/k3/k4。'),
    (10, 26, 'self-attention', 'uses', 'value', '已核对原图中的v^i及V矩阵；按注意力语境限定vi符号别名。'),
    (10, 28, 'self-attention', 'uses', 'softmax', '自注意力矩阵计算图明示softmax归一化。'),
    (10, 35, 'transformer', 'uses', 'multihead', 'Transformer架构图明确多头注意力模块。'),
    (10, 35, 'transformer', 'uses', 'positional', 'Transformer架构图在输入侧明确位置编码。'),
    (10, 36, 'transformer', 'uses', 'scaled-dot-product', 'Transformer页展示Scaled Dot-Product Attention的计算图。'),
    (10, 36, 'scaled-dot-product', 'uses', 'softmax', '缩放点积注意力计算图明示SoftMax。'),
    (10, 39, 'decoder', 'uses', 'mask', '原文decoder使用masked遮挡未来位置的单词。'),
    (10, 39, 'decoder', 'uses', 'multihead', '同页说明decoder中的masked multi-head和multi-head attention。'),
    (10, 52, 'bert', 'uses', 'cls-token', '原图核对的BERT输入表示页使用CLS标记。'),
    (10, 52, 'bert', 'uses', 'sep-token', 'BERT输入表示页使用SEP分隔两个句子。'),
    (10, 52, 'cls-token', 'used_for', 'classification', '原句CLS is a token for classification。'),
    (10, 55, 'bert', 'uses', 'encoder', 'BERT模型页的结构标明Transformer的Encoder。'),
    (10, 61, 'bert', 'has_task', 'mlm', 'BERT训练页明确多分类损失用于预测被掩码词。'),
    (10, 61, 'bert', 'has_task', 'nsp', '同页明确二分类损失用于预测下一句。'),
    (10, 67, 'gpt', 'is_a', 'lm', '页标题为生成式预训练语言模型GPT。'),
    (10, 67, 'gpt', 'is_a', 'generative', '页标题及正文明确GPT采用生成式预训练。'),
    (10, 67, 'gpt', 'trained_by', 'pretraining', '原文GPT采用生成式预训练方法。'),
    (10, 67, 'gpt', 'uses', 'transformer', '原文以Transformer结构说明GPT的单向依赖。'),
    (11, 20, 'bert', 'uses', 'encoder', '原文BERT为Encoder-only架构。'),
    (11, 20, 'gpt', 'uses', 'decoder', '原文GPT-1为Decoder-only架构，作为GPT家族的课程实例。'),
    (11, 20, 'bert', 'trained_by', 'pretraining', '原文BERT用MLM做自监督预训练。'),
    (11, 20, 'bert', 'has_task', 'mlm', '原文明确BERT用掩码语言模型MLM。'),
    (11, 26, 'scaling', 'models_factor', 'compute', '规模定律原文明确列计算量C为刻画因素。'),
    (11, 26, 'scaling', 'models_factor', 'parameters', '规模定律原文明确列模型参数量N。'),
    (11, 26, 'scaling', 'models_factor', 'data-size', '规模定律原文明确列数据大小D。'),
    (11, 32, 'chatgpt', 'trained_by', 'rlhf', '课件ChatGPT诞生页的训练技术栏明确RLHF。'),
    (11, 32, 'chatgpt', 'uses', 'gpt', '同页底座栏明确GPT-3.5系列。'),
    (11, 33, 'gpt-assistant-training', 'has_stage', 'pretraining', 'GPT助手训练流程表明确Pretraining阶段。'),
    (11, 33, 'gpt-assistant-training', 'has_stage', 'sft', '流程表明确Supervised Finetuning与SFT model。'),
    (11, 33, 'gpt-assistant-training', 'has_stage', 'reward-modeling', '流程表明确Reward Modeling阶段。'),
    (11, 33, 'gpt-assistant-training', 'has_stage', 'reinforcement', '流程表明确Reinforcement Learning阶段，不把它与奖励建模模型混为一项。'),
    (11, 33, 'reward-modeling', 'outputs', 'reward-model', '流程表在奖励建模列对应RM model。'),
    (12, 4, 'kg', 'studies', 'knowledge-representation', '原文知识图谱工程研究内容涵盖知识表示。'),
    (12, 4, 'kg', 'studies', 'knowledge-storage', '原文研究内容涵盖知识存储。'),
    (12, 4, 'kg', 'studies', 'knowledge-reasoning', '原文研究内容涵盖知识推理。'),
    (12, 4, 'kg', 'studies', 'graph-construction', '原文研究内容涵盖图谱构建。'),
    (12, 4, 'kg', 'studies', 'kgqa', '原文研究内容涵盖图谱问答。'),
    (12, 4, 'kg', 'intersects_with', 'nlp', '原文明示自然语言处理为知识图谱涉及的交叉领域。'),
    (12, 4, 'kg', 'intersects_with', 'ml', '原文明示机器学习为交叉领域，不声称所有图谱都必须用机器学习。'),
    (12, 4, 'kg', 'intersects_with', 'graph-db', '原文明示图数据库为交叉领域。'),
    (12, 5, 'kg', 'is_a', 'knowledge-base', '定义明确知识图谱是采用图结构表示实体关系的知识库。'),
    (12, 5, 'kg', 'represents', 'entity', '定义明确图结构表示实体。'),
    (12, 5, 'kg', 'represents', 'relation', '定义明确图结构表示实体之间的关系。'),
    (12, 7, 'fact-kg', 'is_a', 'kg', '课件知识图谱分类明确事实知识图谱。'),
    (12, 7, 'concept-kg', 'is_a', 'kg', '分类明确概念知识图谱。'),
    (12, 7, 'language-kg', 'is_a', 'kg', '分类明确语言知识图谱。'),
    (12, 7, 'commonsense-kg', 'is_a', 'kg', '分类明确常识知识图谱。'),
    (12, 7, 'lexical-kg', 'is_a', 'language-kg', '语言知识图谱段以词法知识图谱作为例子。'),
    (12, 7, 'wordnet', 'is_a', 'lexical-kg', '原文WordNet可认为是一种词法知识图谱。'),
    (12, 7, 'hownet', 'is_a', 'lexical-kg', '原文HowNet可认为是一种词法知识图谱。'),
    (12, 8, 'triple', 'part_of', 'kg', '原文知识图谱以三元组为基本元素构成。'),
    (12, 8, 'head-entity', 'part_of', 'triple', '三元组的三个组成项明确含头实体。'),
    (12, 8, 'relation', 'part_of', 'triple', '三个组成项明确含关系。'),
    (12, 8, 'tail-entity', 'part_of', 'triple', '三个组成项明确含尾实体。'),
    (12, 15, 'rdf', 'is_a', 'knowledge-representation', '知识图谱表示页把RDF列为符号表示方法，不把它当存储模型。'),
    (12, 15, 'property-graph', 'is_a', 'knowledge-representation', '同页把属性图列为表示方法。'),
    (12, 15, 'owl', 'is_a', 'knowledge-representation', '同页把OWL本体语言列为符号表示方法，与本体概念分开。'),
    (12, 20, 'attribute-table', 'stores', 'kg', '属性表页明确它是知识图谱数据的存储方案。'),
    (12, 20, 'attribute-table', 'faces_problem', 'sparsity', '课件说明图谱数据稀疏使属性表产生大量空值。'),
    (12, 21, 'vertical-table', 'stores', 'kg', '知识图谱存储页介绍按谓词分表的垂直表方案。'),
    (12, 26, 'neo4j', 'is_a', 'graph-db', '原文直接称图数据库Neo4J。'),
    (12, 26, 'neo4j', 'uses', 'property-graph', '原文将Neo4J与其引导的属性图数据模型对应。'),
    (12, 27, 'neo4j', 'uses', 'cypher', '原文Neo4J采用查询语言Cypher。'),
    (12, 26, 'rdf', 'uses', 'sparql', '原文RDF使用SPARQL查询语言。'),
    (12, 38, 'deduction', 'is_a', 'knowledge-reasoning', '知识图谱推理页明确三类方法含演绎推理。'),
    (12, 38, 'induction', 'is_a', 'knowledge-reasoning', '三类方法含归纳推理，且说明样本归纳不一定正确。'),
    (12, 38, 'abduction', 'is_a', 'knowledge-reasoning', '三类方法含溯因推理。'),
]


def build(workspace):
    sources = {s['chunk_id']: s for s in read_json(workspace / 'sources.json')}
    draft = read_json(workspace / 'graph.json') if (workspace / 'graph.json').exists() else {
        'nodes': [], 'chapters': [], 'metrics': {}, 'spec': {}}
    apply_editorial_vocabulary(draft, sources, {'vocabulary_updates': UPDATES})
    entries = {e['id']: e for e in draft['vocabulary']}
    relations = {}
    normalized = {key: normalized_positions(s['text']) for key, s in sources.items()}
    missing = []
    for lecture, page, subject, predicate, obj, reason in FACTS:
        source = next(s for s in sources.values() if s['name'].startswith(f'lec{lecture} ') and s['page_start'] == page)
        found = match_vocabulary(source['text'], [entries[subject], entries[obj]], allow_compound_ocr=True)
        if not {subject, obj} <= set(found):
            missing.append(f'L{lecture} P{page} {subject}/{obj}')
            continue
        pair = min(((a, b) for a in found[subject] for b in found[obj]),
                   key=lambda pair: max(pair[0]['end'], pair[1]['end']) - min(pair[0]['start'], pair[1]['start']))
        start, end = min(s['start'] for s in pair), max(s['end'] for s in pair)
        start = source['text'].rfind('\n', 0, start) + 1
        # Preserve two surrounding lines so that names remain attached to their predicate.
        before = source['text'].rfind('\n', 0, max(0, start - 1))
        start = 0 if before < 0 else before + 1
        for _ in range(3):
            newline = source['text'].find('\n', end)
            if newline < 0:
                end = len(source['text'])
                break
            end = newline + 1
        quote = source['text'][start:end].strip()
        located = locate_excerpt(source['text'], quote)
        if located is None:
            located = {'start': start, 'end': end}
        refs = [{'page_key': source['chunk_id'], 'start': located['start'], 'end': located['end']}]
        # Identical wording can provide evidence in several lectures, with independently bound offsets.
        if len(quote) >= 24:
            needle = normalized_positions(quote)[0]
            for other in sources.values():
                if other['chunk_id'] == source['chunk_id']:
                    continue
                flat, positions = normalized[other['chunk_id']]
                offset = flat.find(needle)
                if offset >= 0 and flat.find(needle, offset + 1) < 0:
                    refs.append({'page_key': other['chunk_id'], 'start': positions[offset], 'end': positions[offset + len(needle) - 1] + 1})
        if predicate == 'contrasts_with' and subject > obj:
            subject, obj = obj, subject
        ident = content_hash([subject, predicate, obj])[:20]
        row = relations.setdefault(ident, {'source': subject, 'target': obj, 'predicate': predicate,
                                           'reason': reason, 'evidence': []})
        for ref in refs:
            if ref not in row['evidence']:
                row['evidence'].append(ref)
    if missing:
        raise ValueError('已审读事实的端点需核对：' + '; '.join(missing))
    output = {'version': 'agent-source-adjudication-v1', 'reviewer': 'coding_assistant', 'human_gold': False,
        'require_agent_review': True, 'vocabulary_updates': UPDATES, 'decisions': {},
        'relations': list(relations.values()), 'recorded_at': now(),
        'note': '记录已完成的原文审读；重新运行记录器不等于新增独立审校。'}
    write_json(workspace / 'agent-curation.json', output)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    args = parser.parse_args()
    output = build(args.workspace)
    print(json.dumps({'curated_relations': len(output['relations']), 'records': str(args.workspace / 'agent-curation.json')}, ensure_ascii=False))
