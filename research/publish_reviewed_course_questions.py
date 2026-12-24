"""Publish only the question/span pairs accepted in the assistant's final reading."""

from collections import Counter, defaultdict

from research.course_confirmation_supplement import RESERVE
from research.course_confirmation_v2 import BASE, compact, key, read_json, setup, similarity
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json

# Approval covers a specific cohort and physical page, never the whole source page.
SINGLE = {1: [60], 2: [90], 3: [12, 21, 28], 4: [13], 5: [], 6: [], 7: [40],
          8: [6], 9: [12], 10: [73], 11: [16, 24], 12: [7, 22]}
PRACTICE = {1: [79, 91, 112, 131], 2: [33, 45, 58, 73, 83, 84], 3: [6, 10, 14, 15, 17],
            4: [4, 12, 16, 17, 22, 26, 28, 34, 37], 5: [9, 38, 61, 84], 6: [5, 13, 45, 61],
            7: [12, 37, 54, 62], 8: [9, 11, 13, 19, 25, 31, 33, 37], 9: [35, 44, 53],
            10: [16, 52], 11: [12, 13, 14, 15, 21, 25, 31, 35, 39], 12: [5, 8, 23, 36, 38, 39]}

# Rephrase incomplete questions from the inspected draft and preserve only the necessary span.
EDITED = (
    (1, 90, '事件事实性预测要估计什么量？', 'predict the likelihood of event'),
    (1, 107, '语义学结合词义和句法作用推导什么？', '该语句的意义'),
    (1, 50, '信息检索需要找出与什么相关的信息？', "the user's query"),
    (1, 108, '语用学除了研究语言如何实现目标，还研究语境对哪种理解的影响？', '语义理解'),
    (2, 53, 'AMR 的英文全称是什么？', 'Abstract Meaning Representation'),
    (2, 95, '课件说明词义发生变化时，会对句子造成什么影响？', '导致句子理解不同'),
    (4, 27, 'BPE 训练时优先合并什么样的连续字符对？', '最高频连续字符对'),
    (5, 4, '课件中的硬规则把包含“中奖”且金额大于10000的邮件判成什么？', '垃圾邮件'),
    (5, 55, '课件中天气模型的状态转移矩阵是什么形状？', '方阵'),
    (6, 64, '固定当前状态与观测前缀，Viterbi 在所有候选前缀路径上保留哪一种概率？', '最大概率'),
    (7, 7, '课件介绍极大似然的早期思想时，指出应最大化关于观测数据的什么量？', '观测数据的概率密度'),
    (8, 10, '激活函数导数的值域不合适时，会影响训练的哪两方面？', '训练的效率和稳定性'),
    (8, 24, '把词表示为词典大小的向量且仅对应分量为 1 时，课件称其为什么？', '独热码'),
    (9, 19, '课件的 RNN 语言模型用什么运算把输出分数转换成概率？', 'softmax'),
    (9, 41, '课件的字符级 RNN 用什么预测任务进行训练？', 'predict the next char'),
    (9, 86, '课件中的命名实体识别从无结构文本获取哪一类信息？', '实体知识'),
    (10, 38, '编码器—解码器图示中，输出端由线性变换和什么运算组成？', 'Softmax'),
    (10, 62, '课件描述的 BERT 预训练需要人工标注数据吗？', 'does not need manually labeled data'),
    (11, 26, '课件描述 Scaling Law 时并列了哪三类量？', '计算量C，模型参数量N，和数据大小D'),
    (12, 6, '课件展示搜索引擎利用知识图谱时，可以直接提供哪一类输出？', '直接回答用户问题'),
    (2, 98, '省略歧义的成因是什么？', '由于省略所产生的歧义'),
    (2, 102, '机器翻译规则示例中，源句主语为“我”时，英语译文主语是什么？', '英语译文主语 =I'),
    (6, 59, '求给定 HMM 生成观测序列的概率时，课件列出哪些算法？', '前向算法，后向算法'),
    (6, 69, 'Viterbi 递推除了保存最优概率，还需要记下什么以便恢复序列？', '记忆回退路径'),
    (6, 78, 'HMM 的学习问题采用哪个算法？', 'Baum_Welch算法'),
    (9, 43, '字符级 RNN 用重叠片段作输入，训练标签取自什么位置？', 'nextcharis usedaslabel'),
    (9, 54, '课件把所有 RNN 隐层向量汇成句子向量时，列出了哪两种无权重池化方式？', '按位取最大 各隐层向量均值'),
    (9, 55, '除了均值或最大值池化，课件还给出什么量来汇总隐层向量？', '注意力权重'),
    (10, 55, 'BERT 的 NSP 任务预测的是哪一部分？', 'Predict the next sentence'),
    (10, 83, '课件用哪种依赖人类反馈的训练方法降低类人回答数据的构建成本？', 'Reinforcement LearningfromHuman Feedback'),
    (12, 24, '全索引遇到复杂图查询时，课件指出仍需要反复执行什么操作？', '多次自连接操作'),
    (12, 25, '课件说明关系型数据库的多跳图查询为什么开销大，需要执行什么操作？', '大量的连接操作'),
    (12, 27, '在 Cypher 中，用于声明要检索的图模式的关键词是什么？', 'match'),
    (12, 28, 'Neo4j 查找世界杯及其举办国之间的连接时，课件使用哪类查询？', '路径查询'),
)


def publish():
    parent = ROOT / read_json(BASE / 'provisional.json')['folder']
    input_path = parent / 'cohort.json'
    data = read_json(input_path)
    index, historical, old_questions = setup()
    lookup = {(int(s['name'].split()[0][3:]), s['page_start']): s for s in index.sources}
    def fingerprint(source):
        return compact(source['text'].split('\n', 1)[-1])
    old_content = {fingerprint(s) for s in index.sources if key(s) in historical}
    single, practice, seen = [], [], list(map(compact, old_questions))
    single_content = set()
    def lecture(row):
        return int(row['source']['name'].split()[0][3:])

    def add(row, target):
        q = compact(row['question'])
        signature = fingerprint(row['source'])
        if target is single and (signature in old_content or signature in single_content):
            return False
        if (compact(row['answer']) not in compact(row['source']['text']) or q in seen
                or any(similarity(q, old) >= .84 for old in seen if abs(len(old) - len(q)) <= 12)):
            return False
        target.append({**row, 'review_route': 'assistant_read_and_ocr_span_match'})
        if target is single:
            single_content.add(signature)
        seen.append(q)
        return True

    for group, rules, target in [('single', SINGLE, single), ('practice', PRACTICE, practice)]:
        for row in data[group]:
            if row['source']['page_start'] in rules[lecture(row)]:
                add(row, target)
    reserves = []
    for i, (n, p, question, answer) in enumerate((*EDITED, *RESERVE)):
        source = lookup[n, p]
        reserves.append({'id': f'curation-{n}-{p}-{i+1}', 'question': question, 'answer': answer, 'source': source,
                         'new_reference_page': key(source) not in historical})
    occupied = {key(r['source']) for r in single + practice}
    counts = Counter(map(lecture, single))
    for cap in (3, 5, 7):
        for row in reserves:
            if len(single) == 60:
                break
            page = key(row['source'])
            n = lecture(row)
            if counts[n] < cap and row['new_reference_page'] and page not in occupied and add(row, single):
                occupied.add(page)
                counts[n] += 1
    eval_pages = {key(r['source']) for r in single}
    counts_p = Counter(map(lecture, practice))
    for cap in (7, 10, 15):
        for row in reserves:
            if len(practice) == 120:
                break
            n = lecture(row)
            if counts_p[n] < cap and key(row['source']) not in eval_pages and add(row, practice):
                counts_p[n] += 1
    groups = defaultdict(list)
    for row in single:
        groups[lecture(row)].append(row)
    cross = []
    for offset in range(1, 12):
        for n in sorted(groups):
            other = 1 + (n - 1 + offset) % 12
            if other not in groups:
                continue
            left, right = groups[n][(offset - 1) % len(groups[n])], groups[other][offset % len(groups[other])]
            cross.append({'id': f'cross-{len(cross)+1:02}', 'parts': [left, right],
                          'question': f'（1）{left["question"]}\n（2）{right["question"]}'})
            if len(cross) == 40:
                break
        if len(cross) == 40:
            break
    cohort = {'single': single, 'cross': cross, 'scope_refusal': data['scope_refusal'], 'practice': practice}
    spec = {**read_json(parent / 'protocol.json')['spec'], 'curation_sha256': sha256(__file__),
            'provisional_cohort_sha256': sha256(input_path), 'final_cohort_sha256': content_hash(cohort),
            'parent': parent.name, 'selection_note': 'Assistant final reading excludes flawed model approvals. No answer results accessed.'}
    folder = BASE / content_hash(spec)[:24]
    write_json(folder / 'protocol.json', {'spec': spec, 'frozen_at': now()})
    write_json(folder / 'cohort.json', cohort)
    write_json(folder / 'cohort-manifest.json', {'sha256': sha256(folder / 'cohort.json'), 'frozen_at': now(),
               'counts': {k: len(v) for k, v in cohort.items()}, 'single_by_lecture': dict(counts),
               'practice_by_lecture': dict(counts_p)})
    write_json(BASE / 'active.json', {'folder': folder.relative_to(ROOT).as_posix()})
    print(folder, {k: len(v) for k, v in cohort.items()}, counts, counts_p)


if __name__ == '__main__':
    publish()
