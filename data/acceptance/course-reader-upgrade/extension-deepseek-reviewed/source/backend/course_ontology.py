"""Canonical course vocabulary. An entry becomes a node only when found in the slides."""
import re

CHAPTERS = {
    1: 'NLP 概述与任务', 2: '语言、任务与行业应用', 3: '语言学基础与研究方法',
    4: '词汇分析与分词', 5: '概率分类与隐马尔可夫模型', 6: '序列标注与条件随机场',
    7: '统计与神经语言模型', 8: '词向量与表示学习', 9: 'RNN、LSTM 与序列建模',
    10: 'Attention 与 Transformer', 11: '大语言模型训练', 12: '知识图谱与知识推理',
}

# key | label | category | alternative surface forms (normalization, not generated facts)
VOCABULARY = '''
nlp|自然语言处理|concept|Natural Language Processing;NLP
natural-language|自然语言|concept|Natural Language
linguistics|语言学|concept|Linguistics
phonetics|语音学|concept|Phonetics
phonology|音系学|concept|Phonology;音韵学
morphology|形态学|concept|Morphology;词法学;词的形态学
syntax|句法|concept|Syntax
semantics|语义|concept|Semantics
pragmatics|语用学|concept|Pragmatics
discourse|篇章分析|task|Discourse Analysis;篇章任务
ambiguity|歧义|concept|Ambiguity;歧义现象
lexical-ambiguity|词义歧义|concept|词汇歧义;词法歧义
syntactic-ambiguity|句法歧义|concept|结构歧义
semantic-ambiguity|语义歧义|concept|
context|上下文|concept|Context;语境
corpus|语料库|data|Corpus;Corpora
knowledge-base|知识库|data|Knowledge Base;KnowledgeBase
annotation|标注|method|Annotation
tokenization|词语切分|task|Word Tokenization;Tokenization;词语切分（WordTokenization）;Tokenizer
chinese-segmentation|中文分词|task|汉语分词
normalization|词语规范化|task|Word Normalization;词汇规范化
lemmatization|词形还原|method|Lemmatization
stemming|词干提取|method|Stemming;词干抽取
morpheme|语素|concept|Morpheme
word|词汇|concept|词语
simple-word|单纯词|concept|
compound-word|合成词|concept|合成语
inflection|屈折变化|concept|Inflection;屈折
derivation|派生|concept|Derivation
pos|词性|concept|Part of Speech;PartofSpeech;POS
pos-tagging|词性标注|task|POS Tagging;Part-of-Speech Tagging
oov|未登录词|concept|Unknown Words;UnknownWords;OOV;生词
dictionary-segmentation|基于词典的分词|method|基于词典的分词方法
maximum-matching|最大匹配|algorithm|正向最大匹配;逆向最大匹配
bpe|字节对编码（BPE）|algorithm|BPE;Byte Pair Encoding;BytePairEncoding;字节对编码
wordpiece|WordPiece|algorithm|Word Piece
sentencepiece|SentencePiece|artifact|Sentence Piece
mt|机器翻译|task|Machine Translation;MachineTranslation
asr|语音识别|task|Speech Recognition;SpeechRecognition;ASR
tts|语音合成|task|Text-to-Speech;TTS
text-classification|文本分类|task|Text Classification;TextClassification
sentiment|情感分析|task|Sentiment Analysis;SentimentAnalysis;情感分类
parsing|句法分析|task|Syntactic Parsing;SyntacticParsing
dependency|依存句法分析|task|Dependency Parsing;DependencyParsing;依存分析
constituency|成分句法分析|task|Constituency Parsing;短语结构分析
semantic-parsing|语义分析|task|Semantic Parsing;SemanticParsing
srl|语义角色标注|task|Semantic Role Labeling;SRL
amr|抽象语义表示（AMR）|concept|AMR;抽象语义表示
logic|逻辑表达式|concept|逻辑表示;谓词逻辑
ner|命名实体识别|task|Named Entity Recognition;NamedEntityRecognition;NER
ie|信息抽取|task|Information Extraction;InformationExtraction
relation-extraction|关系抽取|task|Relation Extraction;RelationExtraction
event-extraction|事件抽取|task|Event Extraction;EventExtraction
entity-linking|实体链接|task|Entity Linking;EntityLinking
coreference|指代消解|task|共指消解;Coreference Resolution
qa|问答系统|task|Question Answering;QuestionAnswering;自动问答;智能问答
summarization|文本摘要|task|Text Summarization;自动摘要
generation|文本生成|task|Text Generation;TextGeneration
retrieval|信息检索|task|Information Retrieval;InformationRetrieval
dialogue|对话系统|task|Dialogue System;人机对话
supervised|监督学习|method|Supervised Learning;有监督学习
unsupervised|无监督学习|method|Unsupervised Learning
semi-supervised|半监督学习|method|Semi-supervised Learning
reinforcement|强化学习|method|Reinforcement Learning;ReinforcementLearning
rules|规则方法|method|基于规则;规则驱动
statistics|统计方法|method|统计学习
deep-learning|深度学习|method|Deep Learning;DeepLearning
ml|机器学习|method|Machine Learning;MachineLearning
classification|分类|task|Classification;分类任务
generative|生成式模型|model|Generative Model;生成模型;生成式
discriminative|判别式模型|model|Discriminative Model;判别模型;判别式
hard-model|硬模型|model|
soft-model|软模型|model|
svm|支持向量机（SVM）|model|SVM;支持向量机
logistic|逻辑回归|model|Logistic Regression;LogisticRegression
bayes|贝叶斯定理|concept|Bayes Theorem;贝叶斯公式
naive-bayes|朴素贝叶斯|model|Naive Bayes;NaiveBayes;NB分类;朴素贝叶斯分类器
conditional-independence|条件独立假设|concept|条件独立;Conditional Independence
prior|先验概率|concept|Prior Probability
posterior|后验概率|concept|Posterior Probability
likelihood|似然|concept|Likelihood;似然函数
probability|概率|concept|Probability
conditional-probability|条件概率|concept|Conditional Probability
joint-probability|联合概率|concept|Joint Probability
chain-rule|链式法则|concept|概率链式;Chain Rule
mle|极大似然估计|method|Maximum Likelihood;MaximumLikelihood;MLE;最大似然估计
map|最大后验估计|method|Maximum a Posteriori;MAP估计
markov|马尔可夫模型|model|Markov模型;Markov Model;马尔科夫模型
markov-assumption|马尔可夫假设|concept|Markov Assumption;马尔科夫假设;马尔可夫性;马尔科夫性
markov-chain|马尔可夫链|model|Markov Chain;马尔科夫链
hmm|隐马尔可夫模型（HMM）|model|HMM;隐马尔可夫模型;隐马尔科夫模型;HMIM
memm|最大熵马尔可夫模型（MEMM）|model|MEMM;最大熵马尔科夫模型;最大熵马尔可夫模型;最大橘马尔科夫模型
crf|条件随机场（CRF）|model|CRF;条件随机场;Conditional Random Field
max-entropy|最大熵模型|model|Maximum Entropy;最大熵
random-field|随机场|model|Random Field
label-bias|标注偏置|concept|Label Bias;标记偏置;标签偏置;标注偏倚
global-normalization|全局归一化|method|Global Normalization;全局规范化
hidden-state|隐状态|concept|隐藏状态;隐藏序列;隐藏变量
observation|观测序列|data|观察序列;Observation Sequence
transition|状态转移概率|concept|转移概率;Transition Probability;转移矩阵
emission|发射概率|concept|Emission Probability;输出概率;观测概率
initial-state|初始状态概率|concept|初始概率;初始状态分布
viterbi|维特比算法（Viterbi）|algorithm|Viterbi;维特比;Viterbi算法
forward|前向算法|algorithm|Forward Algorithm;前向过程
backward|后向算法|algorithm|Backward Algorithm;后向过程
forward-backward|前向后向算法|algorithm|Forward-Backward;前向-后向算法
baum-welch|Baum-Welch算法|algorithm|Baum-Welch;Baum Welch
em|期望最大化（EM）|algorithm|EM算法;期望最大化;Expectation Maximization
decoding|解码|task|Decoding;译码
dynamic-programming|动态规划|algorithm|Dynamic Programming;DynamicProgramming
sequence-labeling|序列标注|task|Sequence Labeling;序列标记
smoothing|数据平滑|method|模型平滑;平滑方法;平滑技术;Data Smoothing
laplace|拉普拉斯平滑|method|Laplace;Laplace平滑;加一平滑;Add-one
lm|语言模型|model|Language Model;LanguageModel
statistical-lm|统计语言模型|model|Statistical Language Model
probabilistic-lm|概率语言模型|model|
ngram|N-gram语言模型|model|N-gram;Ngram;N-grami;n元文法;n元语法
unigram|Unigram|model|一元语言模型;一元文法
bigram|Bigram|model|二元语言模型;二元文法
trigram|Trigram|model|三元语言模型;三元文法
sparsity|数据稀疏|concept|稀疏性;数据稀疏性;Data Sparsity
backoff|回退平滑（Back-off）|method|Back-off;Backoff;回退
interpolation|插值平滑|method|Interpolation;线性插值
good-turing|Good-Turing平滑|method|Good-Turing
kneser-ney|Kneser-Ney平滑|method|Kneser-Ney;KneserNey
discounting|折扣法|method|Discounting;绝对折扣
perplexity|困惑度|metric|Perplexity;PPL
cross-entropy|交叉熵|metric|Cross Entropy;CrossEntropy
entropy|信息熵|metric|Entropy
nnlm|神经网络语言模型（NNLM）|model|NNLM;Neural Network Language Model
nn|人工神经网络|model|Artificial Neural Network;人工神经网络概述
fnn|前馈神经网络（FNN）|model|FNN;Feedforward;前馈神经网络
dnn|深度神经网络（DNN）|model|DNN;Deep Neural Network
word-vector|词向量|concept|Word Vector;WordVector;Word Embedding;WordEmbedding;词嵌入;分布式词向量
embedding|嵌入表示|concept|Embedding;Embeddings
distributed|分布式表示|concept|Distributed Representation;分布式表达
distributional|分布假说|concept|Distributional Hypothesis;分布式假说
onehot|独热编码|method|One-hot;Onehot;One hot;独热表示
word2vec|Word2vec|model|Word2Vec;Word2vec模型;word2vec
cbow|连续词袋模型（CBOW）|model|CBOW;Continuous Bag of Words;连续词袋
skipgram|Skip-gram|model|Skipgram;Skip gram;Skip-Gram
negative-sampling|负采样|method|Negative Sampling;NegativeSampling
hierarchical-softmax|层次Softmax|method|Hierarchical Softmax;HierarchicalSoftmax;分层Softmax
softmax|Softmax|method|Soft max
glove|GloVe|model|Global Vectors
cooccurrence|共现矩阵|data|Co-occurrence;Cooccurrence;共现频次;共现统计
cosine|余弦相似度|metric|Cosine Similarity;CosineSimilarity
analogy|词类比|task|Analogy;类比任务
gradient-descent|梯度下降|algorithm|Gradient Descent;GradientDescent
backpropagation|反向传播|algorithm|Backpropagation;Back Propagation
activation|激活函数|method|Activation Function;ActivationFunction
sigmoid|Sigmoid|method|Logistic函数
tanh|Tanh|method|双曲正切
relu|ReLU|method|Rectified Linear Unit
rnn|循环神经网络（RNN）|model|RNN;循环神经网络;Recurrent Neural Network
rnn-lm|RNN语言模型|model|RNN-LM;RNNLM
bptt|时间反向传播（BPTT）|algorithm|BPTT;Backpropagation Through Time
vanishing|梯度消失|concept|Vanishing Gradient;Gradient Vanishing
exploding|梯度爆炸|concept|Exploding Gradient;Gradient Explosion
gradient-clipping|梯度裁剪|method|Gradient Clipping;GradientClipping
long-dependency|长期依赖|concept|长距离依赖;Long-term Dependency;Longterm Dependency
birnn|双向RNN|model|BiRNN;Bidirectional RNN;双向循环神经网络
lstm|长短时记忆网络（LSTM）|model|LSTM;长短时记忆网络;Long Short-Term Memory
gru|门控循环单元（GRU）|model|GRU;Gated Recurrent Unit;门控循环单元
forget-gate|遗忘门|concept|Forget gate;Forgetgate
input-gate|输入门|concept|Input gate;Inputgate
output-gate|输出门|concept|Output gate;Outputgate
cell-state|细胞状态|concept|Cell State;CellState;记忆单元;conveyor belt;conveyorbelt
candidate-memory|候选记忆|concept|New values;Newvalues;New value;候选状态;候选记忆值
bilstm|双向LSTM|model|BiLSTM;BLSTM;Bidirectional LSTM
bilstm-crf|BiLSTM-CRF|model|BLSTM-CRF;BiLSTM CRF
elmo|ELMo|model|ELMO
seq2seq|Seq2Seq|model|Sequence-to-Sequence;Sequence to Sequence;序列到序列
encoder|编码器|artifact|Encoder;Encoders
decoder|解码器|artifact|Decoder;Decoders
encoder-decoder|编码器-解码器|model|Encoder-Decoder;Encoder Decoder
attention|注意力机制|method|Attention;注意力
self-attention|自注意力|method|Self-attention;Self Attention;Selfattention
multihead|多头注意力|method|Multi-head;Multihead;Multi head
cross-attention|交叉注意力|method|Cross-attention;Cross Attention
query|查询向量（Query）|concept|Query;查询向量
key|键向量（Key）|concept|键向量
value|值向量（Value）|concept|值向量
scaled-dot-product|缩放点积注意力|method|Scaled Dot-Product;ScaledDot-Product
positional|位置编码|method|Positional Encoding;Position Encoding;PositionalEncoding
residual|残差连接|method|Residual;残差
layernorm|层归一化|method|LayerNorm;Layer Norm;Layer Normalization
transformer|Transformer|model|Transformer模型
ffn|前馈网络（FFN）|artifact|FFN;Feed-Forward Network;Feed Forward Network
mask|掩码|method|Masking;Masked;Mask
bert|BERT|model|Bidirectional Encoder Representations;BERTBase;BERTLarge
cls-token|CLS标记|artifact|[CLS]
sep-token|SEP标记|artifact|[SEP]
binary-classification|二分类|task|Binary Classification;Binaryclassifier;Binary Classifier
mlm|掩码语言建模（MLM）|task|MLM;Masked Language Model;Masked Language Modeling;掩码语言模型;掩码词预测;Predict the masked word;predicting the masked words
nsp|下一句预测（NSP）|task|NSP;Next Sentence;NextSentence;下一句预测;Predict the next sentence;上下句检测
gpt|GPT|model|Generative Pre-trained Transformer
autoregressive|自回归|method|Autoregressive;Auto-regressive
autoencoding|自编码|method|Autoencoding;Auto-encoding
bart|BART|model|Denoising Autoencoder;BART模型
denoising|去噪|method|Denoising;降噪
permutation|排列语言模型|model|Permutation Language Model;排列组合
xlnet|XLNet|model|XLNET
t5|T5|model|Text-to-Text Transfer Transformer
pretraining|预训练|method|Pretraining;Pre-training;Pre training
finetuning|微调|method|Fine-tuning;Finetuning;Fine tuning
transfer|迁移学习|method|Transfer Learning;TransferLearning
downstream|下游任务|task|Downstream Task
llm|大语言模型|model|LLM;Large Language Model;大模型
scaling|Scaling Law|concept|ScalingLaw;Scaling Laws;规模定律;缩放定律
compute|计算预算|concept|计算量;算力
parameters|参数量|concept|Number of parameters;参数数量
training-data|训练数据|data|训练语料;Training Data
sft|监督微调（SFT）|method|SFT;Supervised Fine-Tuning;监督微调
rlhf|人类反馈强化学习（RLHF）|method|RLHF;Reinforcement Learning from Human Feedback;人类反馈
reward-model|奖励模型|model|Reward Model;RewardModel
ppo|近端策略优化（PPO）|algorithm|PPO;Proximal Policy Optimization
dpo|直接偏好优化（DPO）|algorithm|DPO;Direct Preference Optimization
alignment|对齐|method|Alignment
instruction|指令微调|method|Instruction Tuning;指令调优
prompt|提示学习|method|Prompt;提示词
icl|上下文学习（ICL）|method|In-context Learning;ICL
cot|思维链（CoT）|method|Chain of Thought;CoT;思维链
rag|检索增强生成（RAG）|method|RAG;Retrieval Augmented Generation;检索增强生成
moe|混合专家（MoE）|model|MoE;Mixture of Experts;混合专家
distillation|知识蒸馏|method|Distillation;蒸馏
quantization|量化|method|Quantization
lora|低秩适配（LoRA）|method|LoRA;Low Rank Adaptation
hallucination|幻觉|concept|Hallucination
kg|知识图谱|concept|Knowledge Graph;KnowledgeGraph
entity|实体|concept|Entity
relation|关系|concept|Relation
triple|知识三元组|concept|三元组;Triple;Triplet
head-entity|头实体|concept|Head Entity
tail-entity|尾实体|concept|Tail Entity
attribute|属性|concept|Attribute;Property
ontology|本体|concept|Ontology;OWL
rdf|资源描述框架（RDF）|method|RDF;Resource Description Framework
property-graph|属性图|model|Property Graph;PropertyGraph
fact-kg|事实知识图谱|concept|
lexical-kg|词法知识图谱|concept|
concept-kg|概念知识图谱|concept|
wordnet|WordNet|data|Wordnet
hownet|HowNet|data|Hownet;知网
conceptnet|ConceptNet|data|
freebase|Freebase|data|FreeBase
dbpedia|DBpedia|data|
wikidata|Wikidata|data|WikiData
neo4j|Neo4j|artifact|Neo4J
cypher|Cypher|method|
sparql|SPARQL|method|
graph-db|图数据库|artifact|Graph Database
relational-db|关系数据库|artifact|关系型数据库;Relational Database
attribute-table|属性表|method|Property Table;PropertyTable
vertical-table|垂直表|method|Vertical Tables;VerticalTables
full-index|全索引|method|Full Index
knowledge-acquisition|知识获取|task|Knowledge Acquisition
knowledge-fusion|知识融合|task|Knowledge Fusion
knowledge-representation|知识表示|method|Knowledge Representation
knowledge-storage|知识存储|method|Knowledge Storage
knowledge-reasoning|知识推理|task|Knowledge Reasoning
deduction|演绎推理|method|Deductive Reasoning
induction|归纳推理|method|Inductive Reasoning
abduction|溯因推理|method|Abductive Reasoning;假设推理
kgqa|知识图谱问答|task|KGQA;KBQA
kb-completion|知识补全|task|Knowledge Completion;知识图谱补全
link-prediction|链接预测|task|Link Prediction
graph-embedding|知识表示学习|method|Knowledge Embedding;知识图谱嵌入
transe|TransE|model|
precision|精确率|metric|Precision;查准率
recall|召回率|metric|Recall;查全率
f1|F1分数|metric|F1;F-score;F1值
accuracy|准确率|metric|Accuracy
bleu|BLEU|metric|
rouge|ROUGE|metric|
cross-validation|交叉验证|method|Cross Validation
overfitting|过拟合|concept|Overfitting
regularization|正则化|method|Regularization
dropout|Dropout|method|
batch|批训练|method|Batch;批次
loss|损失函数|concept|Loss Function;LossFunction
optimization|优化器|algorithm|Optimizer;Adam;AdamW
cnn|卷积神经网络（CNN）|model|CNN;卷积神经网络
graph-neural|图神经网络（GNN）|model|GNN;图神经网络
acl|ACL|event|Association for Computational Linguistics
emnlp|EMNLP|event|
coling|COLING|event|
naacl|NAACL|event|
'''

PREDICATES = {
    'is_a': '属于', 'part_of': '组成部分', 'uses': '使用', 'used_for': '用于',
    'predicts': '预测', 'outputs': '输出', 'takes_input': '接收输入', 'mitigates': '缓解',
    'contrasts_with': '对比', 'represents': '表示', 'evaluated_by': '评价指标',
    'trained_by': '训练方法', 'extends': '扩展自', 'stores': '存储', 'requires': '依赖',
}


def vocabulary():
    rows = []
    for line in VOCABULARY.strip().splitlines():
        key, label, category, forms = line.split('|')
        aliases = list(dict.fromkeys([label, *[s.strip() for s in forms.split(';') if s.strip()]]))
        # Parenthetical English labels are display names; include the plain Chinese name too.
        plain = re.sub(r'（[^）]+）', '', label)
        if plain != label:
            aliases.append(plain)
        rows.append({'id': key, 'label': label, 'type': category, 'aliases': list(dict.fromkeys(aliases))})
    if len({row['id'] for row in rows}) != len(rows):
        raise ValueError('课程词表包含重复实体 ID。')
    return rows
