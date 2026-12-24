"""Controlled evidence deletion on authored two-source derivations."""

import json
import re
from collections import Counter

from backend.course_text_index import CourseTextIndex, index_folder
from research.course_reader_fair import INDEX, normalize_quote, read
from research.local_reproduction_client import STRING, object_schema
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock
from research.verify_course_rounds import audit_ledger

CAPS = {'requests': 28, 'input_tokens': 229376, 'output_tokens': 10752}
ANCHORS = {
    'bpe': (4, 27, '统计最高频连续字符对', '为 es。'),
    'huffman': (8, 34, '合并两个节点权值最小的树', '左右子树根节点权值之和；'),
    'char': (9, 43, 'A segment is used as input text.', 'Training data: (segment, next char) pairs'),
    'onehot': (8, 24, '最简单的词向量方式是独热码', '中的位置'),
    'bigram': (7, 28, 'bigram 模型(一阶马尔科夫假设', '序列称一阶马尔可夫链'),
}
CASES = (
    ('bpe-huffman-a', ('bpe', 'huffman'), '本题先按 BPE 的第一轮选定一个字符对。候选频次为 ab=3、bc=8、cd=5。用该对频次作为第三棵树的权值，另有两棵树权值 7 和 10。按哈夫曼构造规则，第一次合并所得新树权值是多少？最终值只写整数。', '15'),
    ('bpe-huffman-b', ('bpe', 'huffman'), '候选字符对 lm、mn、no 的频次分别为 11、2、4。先按 BPE 的第一轮选定字符对。取它的频次，与权值 6、10 一同构成哈夫曼的初始森林。第一次合并所得新树权值是多少？最终值只写整数。', '16'),
    ('char-onehot-a', ('char', 'onehot'), '字符级 RNN 的训练串为 axpz，当前输入片段为 axp。用字符表 [x,p,z,a] 按顺序编码该样本的监督标签。最终值只写四维独热向量，如 [1,0,0,0]。', '[0,0,1,0]'),
    ('char-onehot-b', ('char', 'onehot'), '字符级 RNN 的训练串为 fkqm，当前输入片段为 fk。用字符表 [m,k,f,q] 按顺序编码该样本的监督标签。最终值只写四维独热向量，如 [1,0,0,0]。', '[0,0,0,1]'),
    ('bpe-bigram-a', ('bpe', 'bigram'), '前缀 a b c 的候选字符对频次为 ab=2、bc=9。只执行一轮 BPE，再将所得 token 前缀交给二元语言模型预测下一个 token。模型为这一步取哪个 token 作为历史？最终值只写 token。', 'bc'),
    ('bpe-bigram-b', ('bpe', 'bigram'), '前缀 w x y 的候选字符对频次为 wx=8、xy=3。只执行一轮 BPE，再用二元语言模型预测下一个 token。这一步作为历史的 token 是什么？最终值只写 token。', 'y'),
)
CONDITIONS = {'both': (0, 1), 'only_first': (0,), 'only_second': (1,), 'none': ()}
PROMPT = ('你在做闭卷证据实验。根据提供的课件摘录作答，已知量来自题面。先在 facts 中分别写出本题用到的两条规则，'
          '每条规则写 source 和逐字连续 quote。只能使用给定摘录。缺少某条规则的原文就不填写该规则。'
          '只有两条规则均由不同课件摘录直接支持才写 final，否则 final 必须为空字符串。最终值遵守题面格式。')


def excerpts():
    idx = CourseTextIndex(index_folder(ROOT, INDEX))
    sources = {(int(r['name'].split()[0][3:]), r['page_start']): r for r in idx.sources}
    result = {}
    for name, (lecture, page, begin, end) in ANCHORS.items():
        src = sources[lecture, page]
        start = src['text'].index(begin)
        stop = src['text'].index(end, start) + len(end)
        result[name] = {'document_id': src['document_id'], 'name': src['name'], 'physical_page': page,
                        'text': src['text'][start:stop]}
    return result


def canonical(value):
    return re.sub(r'\s+', '', value.casefold()).strip('。')


def run():
    sources = excerpts()
    spec = {'cases': CASES, 'sources': sources, 'conditions': CONDITIONS, 'model': 'qwen3-4b-q4km',
            'source_scope': 'assistant-authored scenario recombinations using already known course material',
            'scope': 'fixed evidence selection, no end-to-end retrieval, six tasks share three templates',
            'caps': CAPS, 'output_cap': 384, 'code_sha256': sha256(__file__),
            'binding_code_sha256': sha256(ROOT / 'research/course_reader_fair.py')}
    base = ROOT / 'research/course_bridge_validation'
    folder = base / content_hash(spec)[:24]
    folder.mkdir(parents=True, exist_ok=True)
    with run_lock(folder):
        if not (folder / 'protocol.json').exists():
            write_json(folder / 'protocol.json', {'spec': spec, 'frozen_at': now()})
        client = LocalModelSession(folder / 'inference', caps=CAPS)
        rows = []
        for ident, bridge, question, expected in CASES:
            ids = ['P' + content_hash([ident, part])[:7] for part in bridge]
            for condition, present in CONDITIONS.items():
                evidence = {ids[i]: sources[bridge[i]]['text'] for i in present}
                fact = object_schema({'source': {'type': 'string', 'enum': ['', *evidence]}, 'quote': STRING})
                schema = object_schema({'facts': {'type': 'array', 'items': fact, 'maxItems': 2}, 'final': STRING})
                path = folder / 'outputs' / f'{ident}-{condition}.json'
                if not path.exists():
                    try:
                        payload = {'question': question, 'excerpts': evidence}
                        raw = client.chat([{'role': 'system', 'content': PROMPT},
                                           {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}], schema=schema, max_tokens=384)
                        result = {'raw': raw, 'parsed': json.loads(raw)}
                    except (RuntimeError, ValueError) as error:
                        result = {'error': str(error)}
                    write_json(path, result)
                value = read(path)
                parsed = value.get('parsed', {})
                bound = {}
                for fact_row in parsed.get('facts', []):
                    source_id = fact_row['source']
                    quote = normalize_quote(evidence[source_id], fact_row['quote']) if source_id in evidence else None
                    if quote:
                        bound[source_id] = quote
                raw_final = parsed.get('final', '').strip()
                delivered = raw_final if len(bound) == 2 else ''
                rows.append({'id': ident, 'condition': condition, 'error': bool(value.get('error')),
                             'raw_attempt': bool(raw_final), 'raw_correct': canonical(raw_final) == canonical(expected),
                             'delivered_correct': canonical(delivered) == canonical(expected),
                             'delivered': delivered, 'all_present_sources_retained': bool(present) and set(evidence) <= set(bound),
                             'bound_quotes': bound})
            print(ident, flush=True)
        summary = {name: dict(Counter({k: sum(r[k] for r in rows if r['condition'] == name) for k in (
            'error', 'raw_attempt', 'raw_correct', 'delivered_correct', 'all_present_sources_retained')}) |
            Counter({'n': len(CASES)})) for name in CONDITIONS}
        write_json(folder / 'results.json', {'summary': summary, 'rows': rows, 'complete': True,
                   'ledger': audit_ledger(folder / 'inference/ledger.sqlite'), 'finished_at': now()})
        write_json(base / 'active.json', {'folder': folder.relative_to(ROOT).as_posix(), 'results_sha256': sha256(folder / 'results.json')})
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    run()
