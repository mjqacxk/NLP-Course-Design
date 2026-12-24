"""Publish a separate assistant-authored practice supplement to the frozen study."""

from collections import Counter

from research.course_confirmation_v2 import BASE, compact, key, read_json, setup, similarity
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json

QUESTIONS = (
    (1, 45, 'NLP 的两个方向中，哪一个负责用自然语言文本表达给定意图？', '自然语言生成'),
    (1, 48, '拼写和语法检查工具检测到错误之后，还能给用户提供什么帮助？', 'Suggesting alternatives for the errors'),
    (1, 51, '课件描述的文本分类任务给文本分配多少个预定义类别？', 'one (or more) pre-defined category'),
    (1, 52, '课件描述的自动摘要，输入可以是一篇文档还是多篇文档？', 'one or more documents'),
    (1, 66, '课件的词法分析例子将 walking 分解成哪两部分？', 'walk+ing'),
    (1, 109, '课件比较语义学与语用学，语用学主要看哪一类制约？', '外部环境因素制约'),
    (2, 46, '课件把 Combinatory Categorical Grammar 缩写为什么？', 'CCG'),
    (2, 47, '成分句法分析的输出是哪种树？', 'syntactic tree of a sentence'),
    (2, 48, '依存句法分析要构建哪种结构来表示句子？', 'dependency tree of a sentence'),
    (2, 51, '课件在词义关系中把 car–vehicle 归入哪类关系？', 'Hyponyms'),
    (2, 60, '零代词消解要检测和解释哪一类代词？', 'dropped pronouns'),
    (2, 62, '实体关系示例里，整体与部分之间的关系用哪个英文标签？', 'PART-WHOLE'),
    (7, 22, '语言模型中可以用字、词、短语或词类作为计算单位，课件统称这些单位为什么？', '统计基元'),
    (7, 28, '一元语言模型在不同词的出现之间采用哪种假设？', '每个词的出现都是独立的'),
    (7, 29, '课件给出的平滑思路，如何调整零概率和原有非零概率？', '使零概率增值，使非零概率下调'),
    (7, 52, '计算一系列很小的词概率时，先取对数主要能避免哪类数值问题？', '避免下溢出'),
    (7, 56, '高阶 N-gram 模型在有限语料上面临哪类计数问题？', '严重的数据稀疏问题'),
    (9, 16, '为什么只看固定长度的历史词可能不够，课件强调复杂长文本需要怎样的历史？', '较长的历史'),
    (9, 17, 'RNN 在不同时间步使用的权重参数有什么关系？', '重用W参数'),
    (9, 18, 'RNN 把上一时刻的哪种内部信息传给当前时刻？', '隐藏层状态'),
    (9, 34, '同一个词的动态词向量依据什么信息计算？', '所在的上下文'),
    (9, 36, 'L 层 ELMo 模型为每个词产生多少个候选向量表示？', '2L+1个向量表示'),
    (9, 63, 'RNN 的梯度消失会削弱保留哪一类信息的能力？', '长距离信息'),
    (9, 69, 'LSTM 遗忘门某一分量为零时，该分量的旧状态如何通过？', 'let nothing through'),
    (10, 10, '课件用自注意力增强 RNN 时，模型优先关注与什么相关的上下文？', 'context relevant to the new input'),
    (10, 13, '课件说明循环结构难以并行训练的直接原因是什么？', '必须按时间步一个接一个算'),
    (10, 18, '课件用哪两类结构概括 Transformer 的基本组成？', 'Self-attention+全连接网络'),
    (10, 39, '解码器的因果掩码阻止当前词关注什么范围的词？', 't时刻之后的单词'),
    (10, 48, 'BERT 的 MLM 示例中，模型输出的概率分布来自句子的哪个位置？', 'output probability distribution at the masked position'),
    (10, 60, '课件的 BERT 输入示例中，把 panda is native to … 接在数学句子后，NSP 的目标标签是什么？', 'Targets: false'),
    (10, 78, '课件说 DeepSpeed 配合 Megatron-LM 能实现哪三类并行？', '数据、张量和流水线三维并行'),
    (10, 80, '指令微调把多种任务统一到哪种框架中？', '生成式自然语言理解框架'),
)


def main():
    index, _, old = setup()
    release = ROOT / read_json(BASE / 'active.json')['folder']
    cohort_file = release / 'cohort.json'
    cohort = read_json(cohort_file)
    seen = [compact(q) for q in old] + [compact(r['question']) for group in ('single', 'practice') for r in cohort[group]]
    testing = {key(r['source']) for r in cohort['single']}
    source_map = {(int(s['name'].split()[0][3:]), s['page_start']): s for s in index.sources}
    limit = 120 - len(cohort['practice'])
    quotas = {1: 6, 2: 4, 7: 5, 9: 6, 10: 8}
    rows, counts = [], Counter()
    for lecture, page, question, answer in QUESTIONS:
        if counts[lecture] >= quotas[lecture]:
            continue
        source = source_map[lecture, page]
        query = compact(question)
        if (key(source) in testing or compact(answer) not in compact(source['text'])
                or any(similarity(query, q) >= .84 for q in seen if abs(len(query) - len(q)) <= 12)):
            print('excluded', lecture, page, question)
            continue
        rows.append({'id': f'practice-supplement-{lecture}-{page}', 'question': question, 'answer': answer, 'source': source,
                     'review_route': 'assistant_authored_from_frozen_ocr', 'human_gold': False})
        seen.append(query)
        counts[lecture] += 1
        if len(rows) == limit:
            break
    if len(rows) != limit:
        raise ValueError(f'The supplement provides {len(rows)}/{limit} qualified questions')
    path = release / 'practice-supplement.json'
    write_json(path, rows)
    write_json(release / 'practice-supplement-manifest.json', {'n': len(rows), 'sha256': sha256(path),
               'cohort_sha256': sha256(cohort_file), 'authoring_code_sha256': sha256(__file__), 'published_at': now()})
    print('Published practice count', len(cohort['practice']) + len(rows))


if __name__ == '__main__':
    main()
