"""Record the assistant's completed visual inspection of the 18 frozen source images."""
from research.bc_course_audit import SOURCE, prepare
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json

REASONS = {
    'visual-nb-priors': '原图四篇文档中 China 三篇、非 China 一篇，先验 3/4 和 1/4。',
    'visual-markov-tip': '按图上初始值和有向边，1×0.3×0.6=0.18。',
    'visual-coin-mle': '指定观测序列的似然无组合系数；图示 MLE 为 k/N。',
    'visual-lstm-config': '核对实际未注释代码：Embedding 维数 128，LSTM 64，recurrent_dropout=0.25。',
    'visual-opt-config': '按 OPT-350M 同一行读取 24 层、16 头、1024 维。',
    'visual-masked-loss': '图上 e 为 cat one-hot，p 为掩码处概率，损失为 CrossEntropy(e,p)。',
    'visual-nb-conditional': '按词频表计数和词表 6，加一平滑得 6/14=3/7 和 2/9。',
    'visual-markov-pos': '按矩阵行到列方向读取 0.5、0.2、0.4，乘积 0.04。',
    'visual-rnn-text-gen-config': '未注释代码第一层 LSTM(150, return_sequences=True)，第二层 LSTM(100)。',
    'visual-nb-sentiment': '原图训练词表 6；忽略未见 good。两类先验与词频给出参考式，正面得分更大。',
    'extension-onehot-size': '按图的 one-hot 定义，24000 维中仅一个为 1，23999 个为 0。',
    'extension-weighted-path': '原图定义单节点带权路径长度为路径长度乘权重，3×5=15。',
    'extension-loss-sum': '原图序列损失公式包含 1/T，(1+2+3+4)/4=2.5。',
    'extension-lstm-parameter-count': '课件四组门控权重总量 4d(d+m)，忽略偏置时 4×8×12=384。',
    'extension-bloom-device-count': '按图中数据、流水线、张量三个维度相乘，8×12×4=384。',
    'extension-full-index-permutations': '按图中 SPO 字段全排列，3!=6。',
    'extension-n-gram-history': '课件条件概率窗口为前 n−1 个，5 元时为 4。',
    'extension-parallel-ratio': '按原表 TPU 数量 64 和 16，倍数 4；不外推为训练性能倍数。',
}


def main():
    folder, spec, cases = prepare()
    visual = [case for case in cases if case.get('image')]
    assert {c['id'] for c in visual} == set(REASONS)
    rows = []
    for case in visual:
        actual = sha256(SOURCE / case['image'])
        assert actual == case['image_sha256']
        rows.append({'id': case['id'], 'image': case['image'], 'image_sha256': actual,
                     'verdict': 'supported', 'reason': REASONS[case['id']]})
    write_json(folder / 'agent-visual-review.json', {
        'reviewer': 'assistant visual inspection; not human', 'human_gold': False,
        'label': 'autonomous_silver', 'dataset_sha256': spec['dataset_sha256'],
        'contact_sheets': ['tmp/bc_review/visual-1.jpg', 'tmp/bc_review/visual-2.jpg', 'tmp/bc_review/visual-3.jpg'],
        'questions': len(rows), 'reviews': rows, 'recorded_at': now()})
    print(f'{len(rows)} visual review records saved')


if __name__ == '__main__':
    main()
