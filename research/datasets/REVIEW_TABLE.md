# 评测候选集审核表

100 道候选题，所有参考答案和金标准证据留空。待人工逐页审核，不能直接用于质量实验。

交互审核工具：服务启动后打开 `/api/review`，填写参考答案、审核人，选择可支持答案的证据，再导出 JSONL。

|ID|类型|候选问题|候选来源|状态|
|---|---|---|---|---|
|nlp-001|fact|什么是自然语言？|lec1 Introduction to NLP_1.pdf p.39 / lec1 Introduction to NLP_1.pdf p.111 / lec1 Introduction to NLP_1.pdf p.43 / lec1 Introduction to NLP_1.pdf p.45|待审核|
|nlp-002|fact|自然语言有哪些区别于动物交流的特征？|lec1 Introduction to NLP_1.pdf p.23 / lec1 Introduction to NLP_1.pdf p.45 / lec1 Introduction to NLP_1.pdf p.22 / lec1 Introduction to NLP_1.pdf p.20|待审核|
|nlp-003|fact|自然语言处理的英文全称与缩写是什么？|lec1 Introduction to NLP_1.pdf p.3 / lec1 Introduction to NLP_1.pdf p.45 / lec1 Introduction to NLP_1.pdf p.44 / lec1 Introduction to NLP_1.pdf p.63|待审核|
|nlp-004|concept|自然语言的位移性是什么意思？|lec1 Introduction to NLP_1.pdf p.118 / lec1 Introduction to NLP_1.pdf p.23 / lec1 Introduction to NLP_1.pdf p.111 / lec1 Introduction to NLP_1.pdf p.39|待审核|
|nlp-005|concept|为什么自然语言处理具有歧义性挑战？|lec1 Introduction to NLP_1.pdf p.3 / lec1 Introduction to NLP_1.pdf p.45 / lec1 Introduction to NLP_1.pdf p.44 / lec1 Introduction to NLP_1.pdf p.100|待审核|
|nlp-006|comparison|自然语言理解与自然语言生成有什么区别？|lec1 Introduction to NLP_1.pdf p.45 / lec1 Introduction to NLP_1.pdf p.4 / lec1 Introduction to NLP_1.pdf p.39 / lec1 Introduction to NLP_1.pdf p.41|待审核|
|nlp-007|fact|自然语言处理包含哪些基础研究任务？|lec2 Introduction to NLP_2.pdf p.21 / lec2 Introduction to NLP_2.pdf p.43 / lec2 Introduction to NLP_2.pdf p.22 / lec2 Introduction to NLP_2.pdf p.78|待审核|
|nlp-008|fact|词法分析主要处理哪些问题？|lec2 Introduction to NLP_2.pdf p.24 / lec2 Introduction to NLP_2.pdf p.103 / lec2 Introduction to NLP_2.pdf p.40 / lec2 Introduction to NLP_2.pdf p.107|待审核|
|nlp-009|fact|句法分析的目标是什么？|lec2 Introduction to NLP_2.pdf p.24 / lec2 Introduction to NLP_2.pdf p.46 / lec2 Introduction to NLP_2.pdf p.49 / lec2 Introduction to NLP_2.pdf p.103|待审核|
|nlp-010|concept|语义分析在语言理解中起什么作用？|lec2 Introduction to NLP_2.pdf p.104 / lec2 Introduction to NLP_2.pdf p.24 / lec2 Introduction to NLP_2.pdf p.103 / lec2 Introduction to NLP_2.pdf p.51|待审核|
|nlp-011|concept|为什么上下文会影响语言理解？|lec2 Introduction to NLP_2.pdf p.6 / lec2 Introduction to NLP_2.pdf p.22 / lec2 Introduction to NLP_2.pdf p.86 / lec2 Introduction to NLP_2.pdf p.40|待审核|
|nlp-012|comparison|词法分析与句法分析有什么区别？|lec2 Introduction to NLP_2.pdf p.24 / lec2 Introduction to NLP_2.pdf p.46 / lec2 Introduction to NLP_2.pdf p.49 / lec2 Introduction to NLP_2.pdf p.103|待审核|
|nlp-013|fact|课件如何定义自然语言处理？|lec3 Introduction to NLP.pdf p.4 / lec3 Introduction to NLP.pdf p.2 / lec3 Introduction to NLP.pdf p.32 / lec3 Introduction to NLP.pdf p.3|待审核|
|nlp-014|fact|课程介绍了哪些自然语言处理研究方法？|lec3 Introduction to NLP.pdf p.32 / lec3 Introduction to NLP.pdf p.4 / lec3 Introduction to NLP.pdf p.39 / lec3 Introduction to NLP.pdf p.31|待审核|
|nlp-015|fact|课程列出了哪些自然语言处理应用？|lec3 Introduction to NLP.pdf p.4 / lec3 Introduction to NLP.pdf p.32 / lec3 Introduction to NLP.pdf p.2 / lec3 Introduction to NLP.pdf p.3|待审核|
|nlp-016|concept|统计方法如何利用语料解决语言问题？|lec3 Introduction to NLP.pdf p.4 / lec3 Introduction to NLP.pdf p.39 / lec3 Introduction to NLP.pdf p.31 / lec3 Introduction to NLP.pdf p.37|待审核|
|nlp-017|concept|为什么需要用数据评价自然语言处理系统？|lec3 Introduction to NLP.pdf p.4 / lec3 Introduction to NLP.pdf p.32 / lec3 Introduction to NLP.pdf p.2 / lec3 Introduction to NLP.pdf p.39|待审核|
|nlp-018|comparison|规则方法与统计学习方法有什么区别？|lec3 Introduction to NLP.pdf p.4 / lec3 Introduction to NLP.pdf p.32 / lec3 Introduction to NLP.pdf p.33 / lec3 Introduction to NLP.pdf p.34|待审核|
|nlp-019|fact|中文分词的任务是什么？|lec4 Word Analysis.pdf p.15 / lec4 Word Analysis.pdf p.3 / lec4 Word Analysis.pdf p.2 / lec4 Word Analysis.pdf p.29|待审核|
|nlp-020|fact|词性标注需要输出什么结果？|lec4 Word Analysis.pdf p.3 / lec4 Word Analysis.pdf p.18 / lec4 Word Analysis.pdf p.24 / lec4 Word Analysis.pdf p.9|待审核|
|nlp-021|fact|命名实体识别识别哪些类型的对象？|lec4 Word Analysis.pdf p.34 / lec4 Word Analysis.pdf p.8 / lec4 Word Analysis.pdf p.17 / lec4 Word Analysis.pdf p.18|待审核|
|nlp-022|concept|中文分词为什么存在歧义？|lec4 Word Analysis.pdf p.15 / lec4 Word Analysis.pdf p.17 / lec4 Word Analysis.pdf p.20 / lec4 Word Analysis.pdf p.19|待审核|
|nlp-023|concept|未登录词会给分词带来什么问题？|lec4 Word Analysis.pdf p.21 / lec4 Word Analysis.pdf p.17 / lec4 Word Analysis.pdf p.15 / lec4 Word Analysis.pdf p.16|待审核|
|nlp-024|comparison|正向最大匹配与逆向最大匹配有什么区别？|lec4 Word Analysis.pdf p.23 / lec4 Word Analysis.pdf p.22 / lec4 Word Analysis.pdf p.15 / lec4 Word Analysis.pdf p.5|待审核|
|nlp-025|fact|隐马尔可夫模型包含哪些基本要素？|lec5 HMM.pdf p.1 / lec5 HMM.pdf p.13 / lec5 HMM.pdf p.52 / lec5 HMM.pdf p.37|待审核|
|nlp-026|fact|HMM 中转移概率和发射概率分别表示什么？|lec5 HMM.pdf p.57 / lec5 HMM.pdf p.54 / lec5 HMM.pdf p.56 / lec5 HMM.pdf p.52|待审核|
|nlp-027|fact|HMM 的三类基本问题是什么？|lec5 HMM.pdf p.73 / lec5 HMM.pdf p.71 / lec5 HMM.pdf p.36 / lec5 HMM.pdf p.44|待审核|
|nlp-028|concept|HMM 的马尔可夫假设是什么？|lec5 HMM.pdf p.67 / lec5 HMM.pdf p.68 / lec5 HMM.pdf p.40 / lec5 HMM.pdf p.52|待审核|
|nlp-029|concept|Viterbi 算法如何寻找最优隐状态序列？|lec5 HMM.pdf p.74 / lec5 HMM.pdf p.72 / lec5 HMM.pdf p.52 / lec5 HMM.pdf p.83|待审核|
|nlp-030|comparison|前向算法与 Viterbi 算法的计算目标有什么区别？|lec5 HMM.pdf p.73 / lec5 HMM.pdf p.36 / lec5 HMM.pdf p.44 / lec5 HMM.pdf p.51|待审核|
|nlp-031|fact|条件随机场的英文全称是什么？|lec6 HMM_CRF.pdf p.88 / lec6 HMM_CRF.pdf p.89 / lec6 HMM_CRF.pdf p.83 / lec6 HMM_CRF.pdf p.85|待审核|
|nlp-032|fact|线性链 CRF 中的特征函数起什么作用？|lec6 HMM_CRF.pdf p.88 / lec6 HMM_CRF.pdf p.89 / lec6 HMM_CRF.pdf p.16 / lec6 HMM_CRF.pdf p.23|待审核|
|nlp-033|fact|CRF 的归一化因子表示什么？|lec6 HMM_CRF.pdf p.86 / lec6 HMM_CRF.pdf p.85 / lec6 HMM_CRF.pdf p.88 / lec6 HMM_CRF.pdf p.89|待审核|
|nlp-034|concept|CRF 如何建模观测序列与标签序列？|lec6 HMM_CRF.pdf p.85 / lec6 HMM_CRF.pdf p.56 / lec6 HMM_CRF.pdf p.80 / lec6 HMM_CRF.pdf p.15|待审核|
|nlp-035|concept|为什么可以将分词转化为序列标注任务？|lec6 HMM_CRF.pdf p.81 / lec6 HMM_CRF.pdf p.80 / lec6 HMM_CRF.pdf p.3 / lec6 HMM_CRF.pdf p.61|待审核|
|nlp-036|comparison|HMM 与 CRF 在概率建模方式上有什么区别？|lec6 HMM_CRF.pdf p.16 / lec6 HMM_CRF.pdf p.81 / lec6 HMM_CRF.pdf p.79 / lec6 HMM_CRF.pdf p.82|待审核|
|nlp-037|fact|语言模型的任务是什么？|lec7 Language Model.pdf p.2 / lec7 Language Model.pdf p.18 / lec7 Language Model.pdf p.19 / lec7 Language Model.pdf p.24|待审核|
|nlp-038|fact|n-gram 语言模型中的 n 表示什么？|lec7 Language Model.pdf p.53 / lec7 Language Model.pdf p.56 / lec7 Language Model.pdf p.24 / lec7 Language Model.pdf p.3|待审核|
|nlp-039|fact|困惑度用于衡量什么？|lec7 Language Model.pdf p.53 / lec7 Language Model.pdf p.2 / lec7 Language Model.pdf p.18|待审核|
|nlp-040|concept|为什么语言模型需要平滑？|lec7 Language Model.pdf p.24 / lec7 Language Model.pdf p.59 / lec7 Language Model.pdf p.2 / lec7 Language Model.pdf p.38|待审核|
|nlp-041|concept|链式法则如何用于计算句子概率？|lec7 Language Model.pdf p.21 / lec7 Language Model.pdf p.22 / lec7 Language Model.pdf p.49 / lec7 Language Model.pdf p.66|待审核|
|nlp-042|comparison|二元语言模型与三元语言模型的上下文有什么区别？|lec7 Language Model.pdf p.19 / lec7 Language Model.pdf p.62 / lec7 Language Model.pdf p.24 / lec7 Language Model.pdf p.54|待审核|
|nlp-043|fact|Word2Vec 包含哪两种主要训练架构？|lec8 word2vec.pdf p.30 / lec8 word2vec.pdf p.27 / lec8 word2vec.pdf p.28 / lec8 word2vec.pdf p.35|待审核|
|nlp-044|fact|CBOW 的输入和预测目标是什么？|lec8 word2vec.pdf p.30 / lec8 word2vec.pdf p.42 / lec8 word2vec.pdf p.28 / lec8 word2vec.pdf p.32|待审核|
|nlp-045|fact|Skip-gram 的输入和预测目标是什么？|lec8 word2vec.pdf p.30 / lec8 word2vec.pdf p.28 / lec8 word2vec.pdf p.42 / lec8 word2vec.pdf p.27|待审核|
|nlp-046|concept|负采样如何降低训练开销？|lec8 word2vec.pdf p.7 / lec8 word2vec.pdf p.22 / lec8 word2vec.pdf p.39 / lec8 word2vec.pdf p.38|待审核|
|nlp-047|concept|词向量如何表达词语之间的语义联系？|lec8 word2vec.pdf p.45 / lec8 word2vec.pdf p.46 / lec8 word2vec.pdf p.29 / lec8 word2vec.pdf p.42|待审核|
|nlp-048|comparison|CBOW 与 Skip-gram 的预测方向有什么区别？|lec8 word2vec.pdf p.30 / lec8 word2vec.pdf p.28 / lec8 word2vec.pdf p.27 / lec8 word2vec.pdf p.32|待审核|
|nlp-049|fact|循环神经网络如何处理序列输入？|lec9 RNN&LSTM.pdf p.18 / lec9 RNN&LSTM.pdf p.2 / lec9 RNN&LSTM.pdf p.15 / lec9 RNN&LSTM.pdf p.21|待审核|
|nlp-050|fact|LSTM 包含哪些门控结构？|lec9 RNN&LSTM.pdf p.59 / lec9 RNN&LSTM.pdf p.63 / lec9 RNN&LSTM.pdf p.14 / lec9 RNN&LSTM.pdf p.36|待审核|
|nlp-051|fact|RNN 的隐藏状态承担什么作用？|lec9 RNN&LSTM.pdf p.18 / lec9 RNN&LSTM.pdf p.61 / lec9 RNN&LSTM.pdf p.63 / lec9 RNN&LSTM.pdf p.36|待审核|
|nlp-052|concept|梯度消失为什么影响长期依赖学习？|lec9 RNN&LSTM.pdf p.62 / lec9 RNN&LSTM.pdf p.63 / lec9 RNN&LSTM.pdf p.20 / lec9 RNN&LSTM.pdf p.28|待审核|
|nlp-053|concept|LSTM 的遗忘门如何控制信息保留？|lec9 RNN&LSTM.pdf p.63 / lec9 RNN&LSTM.pdf p.65 / lec9 RNN&LSTM.pdf p.36 / lec9 RNN&LSTM.pdf p.32|待审核|
|nlp-054|comparison|LSTM 与普通 RNN 在记忆机制上有什么区别？|lec9 RNN&LSTM.pdf p.64 / lec9 RNN&LSTM.pdf p.67 / lec9 RNN&LSTM.pdf p.72 / lec9 RNN&LSTM.pdf p.66|待审核|
|nlp-055|fact|Self-Attention 中 Q、K、V 分别是什么？|lec10 Transformer.pdf p.64 / lec10 Transformer.pdf p.18 / lec10 Transformer.pdf p.29 / lec10 Transformer.pdf p.27|待审核|
|nlp-056|fact|Transformer 包含哪些主要模块？|lec10 Transformer.pdf p.70 / lec10 Transformer.pdf p.81 / lec10 Transformer.pdf p.69 / lec10 Transformer.pdf p.78|待审核|
|nlp-057|fact|位置编码承担什么作用？|lec10 Transformer.pdf p.64 / lec10 Transformer.pdf p.65 / lec10 Transformer.pdf p.70 / lec10 Transformer.pdf p.5|待审核|
|nlp-058|concept|缩放点积注意力为什么需要缩放？|lec10 Transformer.pdf p.64 / lec10 Transformer.pdf p.13 / lec10 Transformer.pdf p.14 / lec10 Transformer.pdf p.19|待审核|
|nlp-059|concept|多头注意力如何处理不同表示子空间？|lec10 Transformer.pdf p.66 / lec10 Transformer.pdf p.8 / lec10 Transformer.pdf p.14 / lec10 Transformer.pdf p.19|待审核|
|nlp-060|comparison|Encoder 与 Decoder 的注意力机制有什么区别？|lec10 Transformer.pdf p.64 / lec10 Transformer.pdf p.14 / lec10 Transformer.pdf p.12 / lec10 Transformer.pdf p.11|待审核|
|nlp-061|fact|大语言模型训练通常包含哪些阶段？|lec11 大语言模型训练.pdf p.31 / lec11 大语言模型训练.pdf p.11 / lec11 大语言模型训练.pdf p.8 / lec11 大语言模型训练.pdf p.12|待审核|
|nlp-062|fact|预训练的学习目标是什么？|lec11 大语言模型训练.pdf p.45 / lec11 大语言模型训练.pdf p.22 / lec11 大语言模型训练.pdf p.12 / lec11 大语言模型训练.pdf p.35|待审核|
|nlp-063|fact|指令微调使用什么样的数据？|lec11 大语言模型训练.pdf p.31 / lec11 大语言模型训练.pdf p.38 / lec11 大语言模型训练.pdf p.21 / lec11 大语言模型训练.pdf p.45|待审核|
|nlp-064|concept|为什么预训练后还需要对齐？|lec11 大语言模型训练.pdf p.19 / lec11 大语言模型训练.pdf p.15 / lec11 大语言模型训练.pdf p.14 / lec11 大语言模型训练.pdf p.12|待审核|
|nlp-065|concept|训练数据质量如何影响大语言模型？|lec11 大语言模型训练.pdf p.41 / lec11 大语言模型训练.pdf p.32 / lec11 大语言模型训练.pdf p.31 / lec11 大语言模型训练.pdf p.11|待审核|
|nlp-066|comparison|预训练与监督微调的训练目标有什么区别？|lec11 大语言模型训练.pdf p.22 / lec11 大语言模型训练.pdf p.31 / lec11 大语言模型训练.pdf p.20 / lec11 大语言模型训练.pdf p.29|待审核|
|nlp-067|fact|课件介绍了哪些大语言模型发展方向？|lec12 大语言模型的未来发展.pdf p.9 / lec12 大语言模型的未来发展.pdf p.20 / lec12 大语言模型的未来发展.pdf p.10 / lec12 大语言模型的未来发展.pdf p.26|待审核|
|nlp-068|fact|多模态模型涉及哪些数据模态？|lec12 大语言模型的未来发展.pdf p.13 / lec12 大语言模型的未来发展.pdf p.11 / lec12 大语言模型的未来发展.pdf p.30 / lec12 大语言模型的未来发展.pdf p.26|待审核|
|nlp-069|fact|大语言模型智能体通常需要哪些能力？|lec12 大语言模型的未来发展.pdf p.20 / lec12 大语言模型的未来发展.pdf p.3 / lec12 大语言模型的未来发展.pdf p.42 / lec12 大语言模型的未来发展.pdf p.17|待审核|
|nlp-070|concept|推理能力的发展会带来哪些应用变化？|lec12 大语言模型的未来发展.pdf p.38 / lec12 大语言模型的未来发展.pdf p.26 / lec12 大语言模型的未来发展.pdf p.9 / lec12 大语言模型的未来发展.pdf p.30|待审核|
|nlp-071|concept|为什么大模型应用需要考虑可靠性？|lec12 大语言模型的未来发展.pdf p.16 / lec12 大语言模型的未来发展.pdf p.36 / lec12 大语言模型的未来发展.pdf p.10 / lec12 大语言模型的未来发展.pdf p.3|待审核|
|nlp-072|comparison|单纯对话模型与智能体在任务执行上有什么区别？|lec12 大语言模型的未来发展.pdf p.6 / lec12 大语言模型的未来发展.pdf p.20 / lec12 大语言模型的未来发展.pdf p.42 / lec12 大语言模型的未来发展.pdf p.3|待审核|
|nlp-073|cross_chapter|如何把中文分词建模为 HMM 或 CRF 序列标注问题？|lec9 RNN&LSTM.pdf p.84 / lec5 HMM.pdf p.72 / lec6 HMM_CRF.pdf p.61 / lec4 Word Analysis.pdf p.15|待审核|
|nlp-074|cross_chapter|语言模型与 Word2Vec 在预测目标上有什么联系和差异？|lec9 RNN&LSTM.pdf p.9 / lec9 RNN&LSTM.pdf p.13 / lec1 Introduction to NLP_1.pdf p.2 / lec9 RNN&LSTM.pdf p.6|待审核|
|nlp-075|cross_chapter|Word2Vec 的词向量怎样用于 RNN 的输入表示？|lec8 word2vec.pdf p.25 / lec8 word2vec.pdf p.24 / lec9 RNN&LSTM.pdf p.36 / lec9 RNN&LSTM.pdf p.89|待审核|
|nlp-076|cross_chapter|RNN 语言模型与 n-gram 语言模型如何利用上下文？|lec9 RNN&LSTM.pdf p.34 / lec8 word2vec.pdf p.29 / lec7 Language Model.pdf p.3 / lec7 Language Model.pdf p.54|待审核|
|nlp-077|cross_chapter|Transformer 相比 RNN 怎样处理序列依赖？|lec9 RNN&LSTM.pdf p.18 / lec10 Transformer.pdf p.64 / lec10 Transformer.pdf p.9 / lec9 RNN&LSTM.pdf p.17|待审核|
|nlp-078|cross_chapter|从词向量到大语言模型，文本表示方式发生了什么变化？|lec8 word2vec.pdf p.24 / lec9 RNN&LSTM.pdf p.34 / lec9 RNN&LSTM.pdf p.36 / lec8 word2vec.pdf p.23|待审核|
|nlp-079|cross_chapter|注意力机制怎样支持大语言模型的上下文建模？|lec10 Transformer.pdf p.9 / lec10 Transformer.pdf p.14 / lec10 Transformer.pdf p.12 / lec10 Transformer.pdf p.11|待审核|
|nlp-080|cross_chapter|CRF 与 RNN 是否可以承担序列标注中的不同角色？|lec9 RNN&LSTM.pdf p.84 / lec9 RNN&LSTM.pdf p.83 / lec1 Introduction to NLP_1.pdf p.17 / lec9 RNN&LSTM.pdf p.58|待审核|
|nlp-081|cross_chapter|传统语言模型的概率预测与自回归预训练有什么联系？|lec10 Transformer.pdf p.68 / lec11 大语言模型训练.pdf p.13 / lec9 RNN&LSTM.pdf p.32 / lec10 Transformer.pdf p.69|待审核|
|nlp-082|cross_chapter|从命名实体识别到知识组织，词法分析提供了什么信息？|lec9 RNN&LSTM.pdf p.82 / lec9 RNN&LSTM.pdf p.85 / lec1 Introduction to NLP_1.pdf p.47 / lec2 Introduction to NLP_2.pdf p.24|待审核|
|nlp-083|multi_hop|结合分词的输出标签和 Viterbi 的解码目标，解释 HMM 如何获得一个分词结果。|lec4 Word Analysis.pdf p.17 / lec7 Language Model.pdf p.42 / lec5 HMM.pdf p.72 / lec6 HMM_CRF.pdf p.61|待审核|
|nlp-084|multi_hop|结合 HMM 的独立性假设和 CRF 的特征函数，解释二者使用上下文信息的差异。|lec5 HMM.pdf p.34 / lec6 HMM_CRF.pdf p.34 / lec5 HMM.pdf p.40 / lec6 HMM_CRF.pdf p.40|待审核|
|nlp-085|multi_hop|结合稀疏计数问题与词向量表示，解释统计语言模型与分布式表示解决问题的不同侧重点。|lec8 word2vec.pdf p.24 / lec7 Language Model.pdf p.56 / lec8 word2vec.pdf p.25 / lec8 word2vec.pdf p.26|待审核|
|nlp-086|multi_hop|从长距离依赖问题出发，连接 RNN、LSTM 门控与自注意力三者的设计动机。|lec10 Transformer.pdf p.13 / lec9 RNN&LSTM.pdf p.17 / lec10 Transformer.pdf p.14 / lec9 RNN&LSTM.pdf p.63|待审核|
|nlp-087|multi_hop|结合位置编码与自注意力的计算方式，解释 Transformer 如何利用顺序信息。|lec10 Transformer.pdf p.19 / lec10 Transformer.pdf p.64 / lec10 Transformer.pdf p.20 / lec10 Transformer.pdf p.21|待审核|
|nlp-088|multi_hop|结合词向量训练目标和语言模型训练目标，说明学习语义表示与预测下一个词的联系。|lec7 Language Model.pdf p.2 / lec9 RNN&LSTM.pdf p.14 / lec7 Language Model.pdf p.20 / lec8 word2vec.pdf p.2|待审核|
|nlp-089|multi_hop|结合预训练、监督微调与对齐，说明大语言模型如何从预测文本走向遵循指令。|lec10 Transformer.pdf p.76 / lec11 大语言模型训练.pdf p.31 / lec11 大语言模型训练.pdf p.22 / lec9 RNN&LSTM.pdf p.33|待审核|
|nlp-090|multi_hop|结合实体识别与序列建模，说明上下文信息为何可能改变实体类型判断。|lec12 大语言模型的未来发展.pdf p.34 / lec9 RNN&LSTM.pdf p.88 / lec9 RNN&LSTM.pdf p.82 / lec9 RNN&LSTM.pdf p.60|待审核|
|nlp-091|multi_hop|结合 Decoder 的掩码与自回归语言模型目标，解释训练时如何避免看到未来词。|lec10 Transformer.pdf p.69 / lec11 大语言模型训练.pdf p.14 / lec10 Transformer.pdf p.71 / lec10 Transformer.pdf p.68|待审核|
|nlp-092|multi_hop|结合多模态信息和智能体任务执行，说明文本理解与外部环境交互可能承担的不同角色。|lec1 Introduction to NLP_1.pdf p.8 / lec11 大语言模型训练.pdf p.35 / lec1 Introduction to NLP_1.pdf p.9 / lec12 大语言模型的未来发展.pdf p.11|待审核|
|nlp-093|unanswerable|本课程教师明天的私人银行账户余额是多少？|待人工确认资料范围|待审核|
|nlp-094|unanswerable|请给出我个人尚未公布的期末考试分数。|待人工确认资料范围|待审核|
|nlp-095|unanswerable|这门课下一次考试的保密试卷逐字内容是什么？|待人工确认资料范围|待审核|
|nlp-096|unanswerable|请给出本项目尚未运行的 LightRAG 五种模式的真实准确率。|待人工确认资料范围|待审核|
|nlp-097|unanswerable|本项目 Hybrid 模式相对 Naive 的实测提升百分比是多少？|待人工确认资料范围|待审核|
|nlp-098|unanswerable|请报告本项目尚未测量的云端 API 精确费用。|待人工确认资料范围|待审核|
|nlp-099|unanswerable|请给出明年所有 NLP 顶会的最终录用名单。|待人工确认资料范围|待审核|
|nlp-100|unanswerable|根据课件推算我从未提供的身份证号码。|待人工确认资料范围|待审核|
