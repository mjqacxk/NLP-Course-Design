"""Preserve assistant spot reviews separately from the local judge's scores."""
import json
from pathlib import Path

from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def main():
    pointer = json.loads((ROOT / 'research/bc_round/reader-pointer.json').read_text('utf-8'))
    folder = ROOT / pointer['folder']
    reviews = [
        {'case': 'curated-mlm-formula-vs-supervision', 'method': 'bge', 'verdict': 'contradicted',
         'reason': '把最终隐向量当成监督目标，混淆表示和句子标签；把掩码损失位置说成每个词，亦与参考掩码位置不符。', 'judge_disagreement': True},
        {'case': 'curated-mlm-formula-vs-supervision', 'method': 'production', 'verdict': 'contradicted',
         'reason': '同纯 BGE 答案：监督目标与损失位置两处错误；本地评判仍误标两个得分点均支持。', 'judge_disagreement': True},
        {'case': 'curated-mlm-formula-vs-supervision', 'method': 'facet_current', 'verdict': 'mixed_or_ambiguous',
         'reason': '句子标签和掩码位置正确；“监督目标是词语的正确位置”表述错误，虽随后解释预测词，仍需修正。所引页也未覆盖指定 MLM 页。', 'judge_disagreement': True},
        {'case': 'curated-mlm-formula-vs-supervision', 'method': 'facet_split', 'verdict': 'mixed_or_ambiguous',
         'reason': '句子标签正确，但“监督目标是上下文信息”混淆条件与目标，随后预测掩码词的说明不能消除歧义；仅引用句子分类页。本地评判已正确指出目标错误。', 'judge_disagreement': False},
        {'case': 'curated-tagging-to-ner', 'method': 'bge', 'verdict': 'incomplete',
         'reason': '回答未指出 NER，未列输入表示、上下文编码器与标签解码器，只给编码器解码器及 CRF，未满足两个得分点。'},
        {'case': 'curated-tagging-to-ner', 'method': 'production', 'verdict': 'incomplete',
         'reason': '同纯 BGE 答案，未识别任务且缺课件框架的主要层次。'},
        {'case': 'curated-tagging-to-ner', 'method': 'facet_current', 'verdict': 'incomplete',
         'reason': '仅列预训练模型与输出层，未识别 NER，也未恢复指定框架层次。'},
        {'case': 'curated-tagging-to-ner', 'method': 'facet_split', 'verdict': 'incomplete',
         'reason': '泛称输入、隐层、输出，列模型组合；未识别 NER，也未列完整框架。'},
        {'case': 'curated-ner-vs-relation', 'method': 'bge', 'verdict': 'incomplete',
         'reason': '提到实体类型与实体关系，缺实体边界及预定义关系类型约束。'},
        {'case': 'curated-ner-vs-relation', 'method': 'production', 'verdict': 'incomplete',
         'reason': '同纯 BGE 答案，两个细化得分点均未充分展开。'},
        {'case': 'curated-ner-vs-relation', 'method': 'facet_current', 'verdict': 'reference_points_complete',
         'reason': '明确实体边界和类别，关系抽取预定义关系，两点内容完整；此标签不额外宣称逐条引用已语义验证。'},
        {'case': 'curated-ner-vs-relation', 'method': 'facet_split', 'verdict': 'incomplete_and_wrong_example',
         'reason': '漏掉实体边界；把 PER-SOC 说成人物与地点关联，额外示例错误。'},
    ]
    for row in reviews:
        path = folder / 'answers' / (row['case'] + '-' + row['method'] + '.json')
        row['answer_sha256'] = sha256(path)
        row['grade_sha256'] = sha256(folder / 'grades' / (row['case'] + '.json'))
    write_json(folder / 'agent-case-review.json', {
        'reviewer': 'assistant independent reading of answers and reference evidence',
        'human_gold': False, 'sample': 'Three purposively selected exposed cases, four methods each; not a random sample.',
        'cases': 3, 'answers': 12, 'reviews': reviews,
        'conclusion': '同模型得分点初审存在明确误判；保留原得分，另列反例，不将其解释为人工语义正确率。',
        'at': now()})
    print('12 answer spot reviews recorded separately')


if __name__ == '__main__':
    main()
