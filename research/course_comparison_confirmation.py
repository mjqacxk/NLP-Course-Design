"""Confirm the unchanged pilot prompts with preselected, freshly phrased comparison queries."""
import json
from pathlib import Path
import requests
from research.paired_course_comparison import evaluate, save

OUT = Path(__file__).with_suffix('')
QUERIES = {
    'extension-annotation-corpora': '两份例子里，北大语料和宾州树库分别怎样把标注写出来？',
    'extension-word-formation': '把两个词根组合，与在词基上添加词缀，各属于哪种构词方式？',
    'extension-hard-soft': '分类器可以直接给类别，也可以给各类别的概率。这两种输出对应什么模型？',
    'extension-retrieval-summary': '用户输入同一条查询时，检索系统和摘要系统交付给用户的结果有何不同？',
    'extension-nnlm-rnn-length': '句子长短不一，固定词窗口的神经语言模型和循环语言模型分别如何利用前文？',
    'extension-input-output-gates': 'LSTM 写入记忆与向外暴露记忆分别受哪个门控制？',
    'extension-prop-vs-rdf': '按课件的配对，属性图与 RDF 各用哪一种语言查询？',
    'extension-classification-targeted': '一句话表扬甲品牌却批评乙品牌。整句情感分类与面向目标的情感分析各给什么结果？',
    'extension-triples-vs-vertical': '在关系数据库里，所有三元组放一张表与按谓词分表，在表结构上有什么区别？',
    'extension-summary-inputs': '单文档和多文档摘要按什么区分？这个维度和抽取或生成有什么关系？',
    'extension-dense-vs-onehot': '每个词只点亮词表中的一位，这是什么编码？短而稠密的词向量能弥补它哪项不足？',
    'extension-beamless-lm-limit': 'N 元模型对历史长度作了什么简化？循环网络训练时为何也可能记不住远处的信息？',
}

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    frozen = OUT / 'inputs.json'
    if not frozen.exists():
        response = requests.get('http://127.0.0.1:8768/api/course-rounds/dataset/latest', timeout=45)
        response.raise_for_status()
        bank = {r['id']: r for r in response.json()['questions']}
        save(frozen, [dict(id=k, question=q, pages={p:s['text'][:1600] for p,s in bank[k]['sources'].items()})
                      for k,q in QUERIES.items()])
    evaluate(OUT, frozen, 713)
