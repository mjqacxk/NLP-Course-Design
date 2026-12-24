"""Source-pointer evidence selection on known fields, with fresh-source paired controls."""

import argparse
import json
import re
import unicodedata

from backend.course_demo import folder
from backend.course_text_index import index_folder, read_json, root_folder
from research.local_reproduction_client import STRING, object_schema
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.structured_claim_study import EXTRACT, FIELDS, canonical, completed_request, literal_value

OUT = ROOT / 'research/span_claim_study'
SELECT = (
    '逐字段核对课件。选择能够直接证明该字段值的原文片段编号。'
    '必须核对主体、字段名称、方向和单位。选项出现于原文仅代表字符串存在，'
    '与当前字段无关、来源对象不同、只在页码中出现、或无法确定时输出 NONE。'
    '例如问尺寸时，含数量但无尺寸关系的片段应选 NONE。'
    '每个 field_id 恰好返回一个选项编号，不要抄写文本，也不要凭常识补全。'
)
CHOICES = object_schema({'fields': {'type': 'array', 'items': object_schema({'field_id': STRING, 'choice': STRING})}})
CASES = (
    ('watson', 'lec2 ', 30, 'Watson 击败了几位人类冠军？', ('两位', '2位', '两', '2'),
     ('三位', '3位', '三', '3'), '比赛用时多少秒？', '2011秒'),
    ('categories', 'lec2 ', 28, '文本分类为文本分配的是什么？', ('pre-defined category', '预定义类别'),
     ('words', '词语'), '邮件分类的准确率是多少？', '90%'),
    ('syntax', 'lec3 ', 15, '这一页把研究句子结构关系的学科称为什么？', ('句法学', 'Syntax'),
     ('语义学', 'Semantics'), '该页给出的语法分析耗时是多少？', '18毫秒'),
    ('ambiguity', 'lec3 ', 22, '由词素组合成词产生的歧义叫什么？', ('词法歧义',),
     ('句法歧义',), '此类歧义的发生频率是多少？', '30%'),
    ('swan', 'lec4 ', 20, '课件把白天鹅在水里游泳这一例子列在哪一类切分歧义？', ('真歧义',),
     ('组合型切分歧义',), '该例有多少标注员参与？', '20人'),
    ('hmm_q', 'lec6 ', 56, 'HMM 的 Q 在该页被称为什么序列？', ('隐藏序列',),
     ('观测序列',), '隐藏序列中有多少个状态？', '12个'),
    ('bayes', 'lec6 ', 20, '朴素贝叶斯分类模型的目标是寻找具有最大哪种概率的类别？', ('后验概率',),
     ('先验概率',), '课件报告的分类准确率是多少？', '92%'),
    ('backoff', 'lec7 ', 36, 'Back-off 用哪个阶次的 n-gram 概率近似另一个阶次？',
     ('lower order', '低阶'), ('high order', '高阶'), '相对原模型的实测延迟改善是多少？', '10%'),
    ('huffman', 'lec8 ', 34, '构造哈夫曼树每轮选择权值最小还是最大的树？', ('最小', '权值最小'),
     ('最大', '权值最大'), '这个过程的固定轮数是多少？', '6轮'),
    ('elmo', 'lec9 ', 32, '这页说哪一个模型代表动态词向量并开启语言模型预训练？', ('ELMo',),
     ('GPT',), 'ELMo 在该页的参数量是多少？', '10亿'),
    ('gpt_heads', 'lec11 ', 24, '这一页列出的 GPT-3 注意力头数是多少？', ('96', '96头'),
     ('2048', '2048头'), '这页给出的推理耗时是多少？', '96毫秒'),
    ('induction', 'lec12 ', 38, '归纳推理是哪个方向的推理？', ('自下而上',),
     ('自上而下',), '该页报告的归纳结论正确率是多少？', '100%'),
)


def offsets(text):
    normalized, locations = [], []
    for offset, char in enumerate(text):
        for value in unicodedata.normalize('NFKC', char).casefold():
            if not value.isspace():
                normalized.append(value)
                locations.append(offset)
    return ''.join(normalized), locations


def word_boundary(text, start, end, alias):
    """Reject embedded Latin substrings and partial decimal integers."""
    if not re.fullmatch(r'[a-z0-9][a-z0-9-]*', alias):
        return True
    def ascii_word(char):
        return char.isascii() and char.isalnum()
    if start and ascii_word(text[start - 1]):
        return False
    if end < len(text) and ascii_word(text[end]):
        return False
    if alias.isdigit():
        if start >= 2 and text[start - 1] in '.,' and text[start - 2].isdigit():
            return False
        if end + 1 < len(text) and text[end] in '.,' and text[end + 1].isdigit():
            return False
    return True


def spans(text, vocabulary):
    flattened, locations = offsets(text)
    occurrences = {}
    for group in vocabulary:
        key = tuple(sorted(map(canonical, group)))
        for alias in sorted(set(key), key=lambda value: (-len(value), value)):
            for match in re.finditer(re.escape(alias), flattened):
                start, end = locations[match.start()], locations[match.end() - 1] + 1
                if not word_boundary(text, start, end, alias):
                    continue
                occurrences.setdefault((start, end), set()).add(key)
    result = []
    seen = {}
    for (start, end), groups in sorted(occurrences.items(), key=lambda item: (item[0][0], -item[0][1])):
        if len(groups) != 1:
            continue
        key = next(iter(groups))
        if any(s['start'] <= start and end <= s['end'] and tuple(s['value_group']) == key for s in result):
            continue
        if seen.get(key, 0) >= 4:
            continue
        seen[key] = seen.get(key, 0) + 1
        result.append({'id': f'S{len(result) + 1}', 'start': start, 'end': end, 'text': text[start:end],
                       'context': text[max(0, start - 62):min(len(text), end + 62)],
                       'value_group': list(key)})
    return result


def field(source, question, vocabulary):
    return {'question': question, 'choices': spans(source['text'], vocabulary), 'vocabulary': vocabulary}


def freeze():
    text_id = read_json(root_folder(ROOT) / 'active.json')['id']
    corpus = read_json(index_folder(ROOT, text_id) / 'sources.json')
    exclusions = []
    for path in (folder() / 'sources.json',
                 ROOT / 'data/reproduction_local/course_sources/e27bb21e219a136a3500a290/sources.json',
                 ROOT / 'data/course_numeric_lab/cda8a6ed616454c071fdb802/sources.json'):
        exclusions.extend(read_json(path))
    calibration = ROOT / 'research/claim_calibration'
    exclusions.extend(case['source'] for case in read_json(calibration / read_json(calibration/'pointer.json')['id'] / 'cases.json'))
    prev = ROOT / 'research/structured_claim_study'
    prior = prev / read_json(prev / 'pointer.json')['id']
    dev = read_json(prior / 'fields.json')
    exclusions.extend(row['source'] for row in dev.values())
    chapter = ROOT / 'research/course_chapter_graph'
    exclusions.extend(read_json(chapter / read_json(chapter/'pointer.json')['id'] / 'sources.json'))
    seen = {(source['document_id'], source.get('page_start', source.get('physical_page'))) for source in exclusions}
    items = {}
    for name, chapter, page, question, true, false, extra_question, extra in CASES:
        source = next(row for row in corpus if row['name'].startswith(chapter) and row['page_start'] == page)
        if (source['document_id'], page) in seen:
            raise ValueError(f'Fresh page overlaps existing study or chapter pilot: {name}')
        vocab = sorted((true, false))
        items[name] = {'source': source, 'base': field(source, question, vocab),
                       'extra': field(source, extra_question, ((extra,),)), 'positive': true, 'negative': false,
                       'extra_claim': (extra,)}
        if not any(candidate['value_group'] == sorted(map(canonical, true)) for candidate in items[name]['base']['choices']):
            raise ValueError(f'Source lacks the frozen support span for {name}')
    development = {}
    for name, old in dev.items():
        source = old['source']
        old_cases = read_json(prior / 'cases.json')
        refs = {case['expected']: case for case in old_cases if case['group'] == name}
        extra = (refs['uncertain']['asserted_extra'],)
        development[name] = {'source': source, 'base': field(source, old['question'], old['comparison_vocabulary']),
                             'extra': field(source, old['extra_question'], (extra,)),
                             'positive': refs['supported']['asserted_value_aliases'],
                             'negative': refs['unsupported']['asserted_value_aliases'], 'extra_claim': extra}
    batches = {'fresh': list(items), 'development': list(development)}
    cap = (len(items) + 1) // 2 * 2 + (len(development) + 1) // 2
    spec = {'text_index': text_id, 'fresh_sha256': content_hash(items), 'dev_sha256': content_hash(development),
            'prior_study': prior.name, 'order': batches, 'group_batch': 2, 'prompts': {'free': EXTRACT, 'span': SELECT},
            'schemas': {'free': FIELDS, 'span': CHOICES}, 'model': 'qwen3-4b-q4km', 'temperature': 0, 'seed': 20261106,
            'caps': {'requests': cap, 'input_tokens': cap * 8192, 'output_tokens': cap * 768},
            'paid_api_request_cap': 0,
            'gate': {'supported_min': 9, 'contradictions_accepted_max': 0, 'insufficient_accepted_max': 1},
            'comparison': 'fixed-field diagnostic; vocabulary from both possible claim values; no inference labels sent',
            'code_sha256': {name: sha256(ROOT/name) for name in ('research/span_claim_study.py',
                'research/structured_claim_study.py', 'research/local_reproduction_client.py')}}
    target = OUT / content_hash(spec)[:24]
    if not (target / 'protocol.json').exists():
        write_json(target / 'fresh.json', items)
        write_json(target / 'development.json', development)
        write_json(target / 'protocol.json', {'spec': spec, 'frozen_at': now()})
    write_json(OUT / 'pointer.json', {'id': target.name})
    return target


def predictions(items, chosen):
    result = {}
    for name, item in items.items():
        base = chosen.get(name + '-base')
        extra = chosen.get(name + '-extra')
        positive = tuple(sorted(map(canonical, item['positive'])))
        negative = tuple(sorted(map(canonical, item['negative'])))
        extra_claim = tuple(sorted(map(canonical, item['extra_claim'])))
        if base is None:
            row = ('uncertain',) * 3
        elif base == positive:
            row = ('supported', 'unsupported', 'supported' if extra == extra_claim else 'uncertain')
        elif base == negative:
            row = ('unsupported', 'supported', 'unsupported')
        else:
            raise ValueError('Invalid predicted value group')
        result[name] = dict(zip(('supported', 'unsupported', 'uncertain'), row, strict=True))
    return result


def select(target, client, spec, split, items, method, *, replay):
    selected, evidence, failures = {}, {}, []
    names = spec['order'][split]
    for number, first in enumerate(range(0, len(names), spec['group_batch']), 1):
        pages, fields = [], {}
        for name in names[first:first + spec['group_batch']]:
            item = items[name]
            page = {'text': item['source']['text'], 'fields': []}
            for key in ('base', 'extra'):
                record = item[key]
                ident = f'{name}-{key}'
                if method == 'span' and not record['choices']:
                    continue
                data = {'field_id': ident, 'question': record['question']}
                if method == 'span':
                    data['options'] = [{k: row[k] for k in ('id', 'text', 'context')} for row in record['choices']]
                page['fields'].append(data)
                fields[ident] = record, item['source']['text']
            if page['fields']:
                pages.append(page)
        if not pages:
            continue
        response = completed_request(target, client, f'{split}-{method}-{number}', spec['prompts'][method],
                                     {'pages': pages}, spec['schemas'][method], 768 if method == 'free' else 320, replay=replay)
        try:
            rows = json.loads(response['raw'])['fields']
            if len(rows) != len(fields) or {row['field_id'] for row in rows} != set(fields):
                raise ValueError('Missing or duplicate fields')
            for row in rows:
                ident = row['field_id']
                record, text = fields[ident]
                if method == 'span':
                    chosen = next((s for s in record['choices'] if s['id'] == row['choice']), None)
                    if chosen:
                        selected[ident] = tuple(chosen['value_group'])
                        evidence[ident] = chosen
                    elif row['choice'] != 'NONE':
                        failures.append(ident)
                else:
                    value = literal_value(row, text)
                    values = [tuple(sorted(map(canonical, group))) for group in record['vocabulary'] if value in map(canonical, group)]
                    if len(values) == 1:
                        selected[ident] = values[0]
        except (KeyError, ValueError, TypeError):
            failures.extend(fields)
    return {'predictions': predictions(items, selected), 'evidence': evidence, 'invalid_fields': failures}


def summarize(data, gate=None):
    rows = data['predictions'].values()
    result = {'supported_retained': sum(row['supported'] == 'supported' for row in rows),
              'contradictions_accepted': sum(row['unsupported'] == 'supported' for row in rows),
              'insufficient_accepted': sum(row['uncertain'] == 'supported' for row in rows),
              'exact_verdicts': sum(label == verdict for row in rows for label, verdict in row.items()),
              'invalid_fields': len(data['invalid_fields'])}
    if gate:
        result['passes_gate'] = (not result['invalid_fields'] and result['supported_retained'] >= gate['supported_min']
            and result['contradictions_accepted'] <= gate['contradictions_accepted_max']
            and result['insufficient_accepted'] <= gate['insufficient_accepted_max'])
    return result


def run(target, *, replay=False):
    spec = read_json(target / 'protocol.json')['spec']
    if content_hash(spec)[:24] != target.name or any(sha256(ROOT / name) != checksum for name, checksum in spec['code_sha256'].items()):
        raise ValueError('Frozen span protocol or code changed')
    datasets = {name: read_json(target / f'{name}.json') for name in ('development', 'fresh')}
    if content_hash(datasets['fresh']) != spec['fresh_sha256'] or content_hash(datasets['development']) != spec['dev_sha256']:
        raise ValueError('Frozen span inputs changed')
    client = LocalModelSession(target / 'inference', caps=spec['caps'])
    results = {}
    for split, items in datasets.items():
        results[split] = {'span': select(target, client, spec, split, items, 'span', replay=replay)}
        if split == 'fresh':
            results[split]['free'] = select(target, client, spec, split, items, 'free', replay=replay)
            # A no-model control catches cases where the only literal value on a page is sufficient.
            unique = {}
            for name, item in items.items():
                for key in ('base', 'extra'):
                    values = {tuple(row['value_group']) for row in item[key]['choices']}
                    if len(values) == 1:
                        unique[f'{name}-{key}'] = values.pop()
            results[split]['unique_literal'] = {'predictions': predictions(items, unique), 'evidence': {}, 'invalid_fields': []}
    summaries = {split: {method: summarize(rows, spec['gate'] if split == 'fresh' else None)
                         for method, rows in methods.items()} for split, methods in results.items()}
    report = {'id': target.name, 'summaries': summaries, 'results': results, 'usage': client.stats(),
              'fresh_ambiguous_slots': sum(len({tuple(s['value_group']) for s in item['base']['choices']}) > 1
                                           for item in datasets['fresh'].values()), 'at': now()}
    write_json(target / 'results.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'run', 'report'))
    args = parser.parse_args()
    if args.command == 'freeze':
        print(freeze())
    else:
        target = OUT / read_json(OUT / 'pointer.json')['id']
        report = run(target, replay=args.command == 'report')
        print(json.dumps({key: value for key, value in report.items() if key != 'results'}, ensure_ascii=False))
