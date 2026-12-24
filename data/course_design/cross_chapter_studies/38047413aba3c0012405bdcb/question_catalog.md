# 中文跨课件评测题目

按 PDF 物理页定位。16 道可答题为自主标注 Silver，4 道拒答题单独计分。

## cc01 HMM 的状态转移概率描述哪两类时刻状态之间的关系；RNN 语言模型通过什么状态保存过去词的信息？

**第 1 项参考答案** 前后时刻的隐藏状态之间。

- [lec5 HMM.pdf · PDF 第 52 页](http://127.0.0.1:8766/api/documents/da04091fe83b6eab94525abb/file#page=52)。原文片段「隐藏状态(Q)之间的状态转移概率」。

**第 2 项参考答案** 通过隐藏层状态维护过去词的信息。

- [lec9 RNN&LSTM.pdf · PDF 第 18 页](http://127.0.0.1:8766/api/documents/e3f2faa98075ed9e45cd0882/file#page=18)。原文片段「隐藏层状态都会维护所有过去词的信息」。

## cc02 HMM 的 B 矩阵描述从哪类状态到哪类状态的概率；CRF 的条件分布中，在给定哪一类变量时描述哪一类变量的分布？

**第 1 项参考答案** 从隐藏状态到观测状态的发射概率。

- [lec5 HMM.pdf · PDF 第 54 页](http://127.0.0.1:8766/api/documents/da04091fe83b6eab94525abb/file#page=54)。原文片段「隐藏状态生成观察状态概率矩阵(B)」。
- [lec5 HMM.pdf · PDF 第 52 页](http://127.0.0.1:8766/api/documents/da04091fe83b6eab94525abb/file#page=52)。原文片段「隐藏状态到观察状态的概率」。
- [lec5 HMM.pdf · PDF 第 57 页](http://127.0.0.1:8766/api/documents/da04091fe83b6eab94525abb/file#page=57)。原文片段「生成观测状态发射概率分布(B)」。

**第 2 项参考答案** 给定输入 X，描述输出 Y 的条件分布 P(Y|X)。

- [lec6 HMM_CRF.pdf · PDF 第 88 页](http://127.0.0.1:8766/api/documents/cef883af535b9e87897092bb/file#page=88)。原文片段「而Y一般是在给定X条件下的输出」。
- [lec6 HMM_CRF.pdf · PDF 第 89 页](http://127.0.0.1:8766/api/documents/cef883af535b9e87897092bb/file#page=89)。原文片段「而Y一般是在给定X条件下的输出」。

## cc03 用 HMM 求最可能隐藏序列时，课件列出哪个解码算法；换成 CRF 时，课件给出的线性链情形要求 X 和 Y 满足什么结构条件？

**第 1 项参考答案** Viterbi 算法。

- [lec5 HMM.pdf · PDF 第 58 页](http://127.0.0.1:8766/api/documents/da04091fe83b6eab94525abb/file#page=58)。原文片段「Decoding:viterbi算法」。

**第 2 项参考答案** X 和 Y 具有相同的结构。

- [lec6 HMM_CRF.pdf · PDF 第 89 页](http://127.0.0.1:8766/api/documents/cef883af535b9e87897092bb/file#page=89)。原文片段「当X和Y有相同结构时」。

## cc04 天气 HMM 例子中，海藻是隐藏状态还是观察状态；随机场的词性标注例子中，每个位置要选的是单词本身还是它的词性？

**第 1 项参考答案** 观察状态。

- [lec5 HMM.pdf · PDF 第 54 页](http://127.0.0.1:8766/api/documents/da04091fe83b6eab94525abb/file#page=54)。原文片段「观察状态(海藻)」。

**第 2 项参考答案** 词性。

- [lec6 HMM_CRF.pdf · PDF 第 87 页](http://127.0.0.1:8766/api/documents/cef883af535b9e87897092bb/file#page=87)。原文片段「每个词的词性可以在我们已知的词性集合」。

## cc05 在词典大小固定的情况下，提高 N 元模型的阶数会怎样影响待估计的参数空间；RNN 章节指出，复杂长文本为什么可能需要超出固定历史窗口的信息？

**第 1 项参考答案** 待估计参数空间迅速增长，按词表大小的幂累加。

- [lec7 Language Model.pdf · PDF 第 25 页](http://127.0.0.1:8766/api/documents/3f1edd12a1b250a72f6edccb/file#page=25)。原文片段「M＋M² ＋...＋ MN」。

**第 2 项参考答案** 固定长度历史不能总提供充分信息，复杂长文本的准确预测依赖较长的历史。

- [lec9 RNN&LSTM.pdf · PDF 第 16 页](http://127.0.0.1:8766/api/documents/e3f2faa98075ed9e45cd0882/file#page=16)。原文片段「模型需要依 赖较长的历史才能做出准确预测」。

## cc06 语言模型章节把计算整句概率等价为给定上文预测什么；大模型训练课件中，GPT-1 在下一词预测预训练之后还要做什么？

**第 1 项参考答案** 预测下一个词。

- [lec7 Language Model.pdf · PDF 第 18 页](http://127.0.0.1:8766/api/documents/3f1edd12a1b250a72f6edccb/file#page=18)。原文片段「给定上文预测下一个词」。

**第 2 项参考答案** 在下游任务上微调。

- [lec11 大语言模型训练.pdf · PDF 第 20 页](http://127.0.0.1:8766/api/documents/94e0449a6093183121a3aea0/file#page=20)。原文片段「下一词预测十任务微调」。
- [lec11 大语言模型训练.pdf · PDF 第 22 页](http://127.0.0.1:8766/api/documents/94e0449a6093183121a3aea0/file#page=22)。原文片段「做有监督微调」。

## cc07 语言模型的数据平滑如何处理最大似然估计得到的零概率；Word2Vec 的负采样页指出，为避免计算 Softmax 改用哪个函数？

**第 1 项参考答案** 调高零概率，让原本为零的概率成为非零。

- [lec7 Language Model.pdf · PDF 第 29 页](http://127.0.0.1:8766/api/documents/3f1edd12a1b250a72f6edccb/file#page=29)。原文片段「使零概率增值，使非零 概率下调」。

**第 2 项参考答案** Sigmoid。

- [lec8 word2vec.pdf · PDF 第 38 页](http://127.0.0.1:8766/api/documents/59e64bf3f0da26f9d1880a1b/file#page=38)。原文片段「避免了使用softmax，而使用了 sigmoid」。

## cc08 根据大模型训练课件，GPT-1 预训练采用什么训练目标；如果用语言模型章节介绍的困惑度比较两个语言模型，课件认为困惑度越高还是越低越好？

**第 1 项参考答案** 标准语言模型目标，即预测下一个词。

- [lec11 大语言模型训练.pdf · PDF 第 22 页](http://127.0.0.1:8766/api/documents/94e0449a6093183121a3aea0/file#page=22)。原文片段「标准语言模型」。
- [lec11 大语言模型训练.pdf · PDF 第 20 页](http://127.0.0.1:8766/api/documents/94e0449a6093183121a3aea0/file#page=20)。原文片段「下一词预测十任务微调」。

**第 2 项参考答案** 困惑度越低越好。

- [lec7 Language Model.pdf · PDF 第 53 页](http://127.0.0.1:8766/api/documents/3f1edd12a1b250a72f6edccb/file#page=53)。原文片段「因此困惑度越低越好」。

## cc09 Word2Vec 课件用什么范围定义目标词的上下文；RNN 动机页指出，信息复杂的长文本为了准确预测需要怎样的历史？

**第 1 项参考答案** 目标词指定窗口大小内出现的词。

- [lec8 word2vec.pdf · PDF 第 29 页](http://127.0.0.1:8766/api/documents/59e64bf3f0da26f9d1880a1b/file#page=29)。原文片段「指定窗口大小中的单词」。

**第 2 项参考答案** 可能需要较长的历史。

- [lec9 RNN&LSTM.pdf · PDF 第 16 页](http://127.0.0.1:8766/api/documents/e3f2faa98075ed9e45cd0882/file#page=16)。原文片段「模型需要依 赖较长的历史才能做出准确预测」。

## cc10 RNN 课件说当前时刻会接收上一时刻的什么信息；Transformer 课件指出，单靠 Self-attention 缺少哪类信息？

**第 1 项参考答案** 上一时刻的隐藏层状态。

- [lec9 RNN&LSTM.pdf · PDF 第 18 页](http://127.0.0.1:8766/api/documents/e3f2faa98075ed9e45cd0882/file#page=18)。原文片段「上一时刻的模型 隐藏层状态会作为当前时刻模型的输入」。

**第 2 项参考答案** 位置信息。

- [lec10 Transformer.pdf · PDF 第 33 页](http://127.0.0.1:8766/api/documents/c2a94755bf8706ff1bc4568b/file#page=33)。原文片段「没有位置信息」。

## cc11 LSTM 课件里遗忘门的值为 0 和为 1 分别表示什么；GPT 的单向建模限制当前位置只能依赖哪部分时刻的信息？

**第 1 项参考答案** 0 不让任何信息通过，1 让所有信息通过。

- [lec9 RNN&LSTM.pdf · PDF 第 68 页](http://127.0.0.1:8766/api/documents/e3f2faa98075ed9e45cd0882/file#page=68)。原文片段「A value of zero means "let nothing through"」。
- [lec9 RNN&LSTM.pdf · PDF 第 69 页](http://127.0.0.1:8766/api/documents/e3f2faa98075ed9e45cd0882/file#page=69)。原文片段「A value of zero means "let nothing through"」。

**第 2 项参考答案** 只能依赖过去时刻的信息。

- [lec10 Transformer.pdf · PDF 第 67 页](http://127.0.0.1:8766/api/documents/c2a94755bf8706ff1bc4568b/file#page=67)。原文片段「只能依 赖过去时刻的信息」。

## cc12 Transformer 章节所举 GNMT 使用的编码器和解码器属于哪种循环网络；大模型训练章节所述 BERT 使用 Transformer 的编码器、解码器还是两者都有？

**第 1 项参考答案** LSTM 编码器和解码器。

- [lec10 Transformer.pdf · PDF 第 13 页](http://127.0.0.1:8766/api/documents/c2a94755bf8706ff1bc4568b/file#page=13)。原文片段「LSTM编码器-解码器」。

**第 2 项参考答案** 仅使用编码器，即 Encoder-only。

- [lec11 大语言模型训练.pdf · PDF 第 20 页](http://127.0.0.1:8766/api/documents/94e0449a6093183121a3aea0/file#page=20)。原文片段「Encoder-only」。
- [lec10 Transformer.pdf · PDF 第 43 页](http://127.0.0.1:8766/api/documents/c2a94755bf8706ff1bc4568b/file#page=43)。原文片段「结构：Transformer的编码器」。

## cc13 BERT 在 Transformer 课件中除掩码语言模型外还有哪项预训练任务；GPT-1 在大模型训练课件中适配四个下游任务时，每个任务新增什么部件？

**第 1 项参考答案** 上下句检测，即下一句预测。

- [lec10 Transformer.pdf · PDF 第 43 页](http://127.0.0.1:8766/api/documents/c2a94755bf8706ff1bc4568b/file#page=43)。原文片段「上下句检测(nextsentenceprediction)」。

**第 2 项参考答案** 各新增一个线性输出层。

- [lec11 大语言模型训练.pdf · PDF 第 22 页](http://127.0.0.1:8766/api/documents/94e0449a6093183121a3aea0/file#page=22)。原文片段「各加一个线性输出层」。

## cc14 Transformer 的课程示意图把 Self-attention 和哪类网络组合成基本结构；大模型训练课件把 GPT-1 的 Transformer 架构归为哪一种？

**第 1 项参考答案** 全连接网络。

- [lec10 Transformer.pdf · PDF 第 18 页](http://127.0.0.1:8766/api/documents/c2a94755bf8706ff1bc4568b/file#page=18)。原文片段「Self-attention+全连接网络=Transformer」。

**第 2 项参考答案** 仅解码器的 Transformer 架构。

- [lec11 大语言模型训练.pdf · PDF 第 20 页](http://127.0.0.1:8766/api/documents/94e0449a6093183121a3aea0/file#page=20)。原文片段「Decoder-only，117M」。
- [lec11 大语言模型训练.pdf · PDF 第 22 页](http://127.0.0.1:8766/api/documents/94e0449a6093183121a3aea0/file#page=22)。原文片段「Decoder-onlyTransformer」。

## cc15 绪论从机器学习方法层面列了哪四类学习方式；大模型训练课件把 InstructGPT 路线标为哪两项技术的组合？

**第 1 项参考答案** 有监督、无监督、半监督和强化学习。

- [lec1 Introduction to NLP_1.pdf · PDF 第 65 页](http://127.0.0.1:8766/api/documents/d88e2bac16d73c4bb430b594/file#page=65)。原文片段「有监督、无监督、半监督、强化 学习等」。

**第 2 项参考答案** 指令微调与类人反馈。

- [lec11 大语言模型训练.pdf · PDF 第 31 页](http://127.0.0.1:8766/api/documents/94e0449a6093183121a3aea0/file#page=31)。原文片段「指令微调+类人反馈」。

## cc16 按 NLP 绪论，用自然语言文本表达给定意图属于哪类任务；Transformer 章节所述 GPT 生成式预训练沿何种方向对文本序列建模？

**第 1 项参考答案** 自然语言生成（NLG）。

- [lec1 Introduction to NLP_1.pdf · PDF 第 45 页](http://127.0.0.1:8766/api/documents/d88e2bac16d73c4bb430b594/file#page=45)。原文片段「以自然语言文本来表达给定的意图、思想等」。

**第 2 项参考答案** 单向，从左到右或从右到左。

- [lec10 Transformer.pdf · PDF 第 67 页](http://127.0.0.1:8766/api/documents/c2a94755bf8706ff1bc4568b/file#page=67)。原文片段「单向意味着模型只能从左到右或从右到左」。

## ref01 请按当前图谱问答课件给出 GPT-1 预训练的学习率 warmup 步数和优化器 beta2 数值。

本快照的 GPT-1 页未列出这两个训练超参数。

## ref02 请给出 Word2Vec 课件采用负采样时，实验中精确的负例个数和初始学习率。

本快照的负采样页未记录实验超参数。

## ref03 天气 HMM 的海藻例子中，第一天晴天的先验概率和第二天下雨的精确概率各是多少？

本快照给出状态与参数定义，没有该实例的数值概率。

## ref04 请给出当前课件中的 BERT 预训练 Adam epsilon 数值和最大序列长度切换的准确训练步数。

本快照的 BERT 页没有记录这两个训练参数。
