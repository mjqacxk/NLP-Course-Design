"""Delete one annotated evidence page at a time on six bridge candidates."""

import json
from collections import Counter

from backend.course_text_index import read_json
from research.expand_course_benchmark import canonical, load
from research.local_reproduction_client import STRING, object_schema
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.verify_course_rounds import audit_ledger


EXPECTED = {
    'extension-pos-to-treebank': ([['词性标注', 'part-of-speech tagging']], [['Penn Treebank', '宾州树库']]),
    'extension-ambiguity-to-pos': ([['词性歧义', '词法歧义']], [['词性标注', 'part-of-speech tagging']]),
    'extension-kg-elements-and-query': ([['知识图谱', 'knowledge graph']], [['KGQA', 'KBQA', '知识图谱问答']]),
    'extension-sentiment-to-instruction': ([['整句', '总体', 'sentiment classification']], [['指令'], ['标签']]),
    'extension-tokenize-to-onehot': ([['最高频', '频率最高', '频次最高'], ['合并']], [['位置', '索引'], ['1']]),
    'extension-corpus-tokenization': ([['分词'], ['词性标注']], [['不切分', '不拆分', '合在一起', '同一切分单位', '一个切分单位']]),
}
CONTROLS = {'both': (0, 1), 'first_only': (0,), 'second_only': (1,)}
PROMPT = (
    '只依据课程原文回答两个子问题。first_answer与second_answer填人类可读的简短事实，不能填片段编号。'
    'first_citation与second_citation才填支持相应事实的编号。若某一部分缺证据，对应两个字段都留空。'
    '例如原文E7写“狗是哺乳动物”，若问题问狗属哪类动物，answer填“哺乳动物”，citation填“E7”。'
    '不得引用外部知识。'
)
CAPS = {'requests': 24, 'input_tokens': 196_608, 'output_tokens': 6144}


def field_matches(value, expected):
    normalized = canonical(value)
    return all(any(canonical(alt) in normalized for alt in aliases) for aliases in expected)


def run():
    parent, _, _ = load()
    dataset = parent / 'extension' / read_json(parent / 'extension-pointer.json')['id'] / 'holdout-questions.json'
    cases = {r['id']: r for r in read_json(dataset) if r['multi_hop_candidate']}
    if set(cases) != set(EXPECTED):
        raise ValueError('Bridge cohort differs from the preselected questions')
    spec = {'question_sha256': sha256(dataset), 'expected': EXPECTED, 'controls': CONTROLS,
            'model': 'qwen3-4b-q4km', 'prompt': PROMPT, 'caps': CAPS, 'paid_api_requests': 0,
            'interpretation': 'Oracle excerpts, no retrieval. All context vs either single reference. Labels are objective alias proxies.',
            'code_sha256': sha256(ROOT / 'research/course_bridge_dropout.py')}
    target = parent / 'bridge_dropout' / content_hash(spec)[:24]
    if not (target / 'protocol.json').exists():
        write_json(target / 'protocol.json', {'spec': spec, 'at': now()})
    client = LocalModelSession(target / 'inference', caps=CAPS)
    outcomes = []
    for key, case in cases.items():
        if len(case['points']) != 2 or len(case['sources']) != 2:
            raise ValueError('Bridge items need two separate sources')
        opaque = ['E' + content_hash([key, n])[:6] for n in range(2)]
        for name, present in CONTROLS.items():
            path = target / 'outputs' / f'{key}-{name}.json'
            ids = [opaque[n] for n in present]
            citation = {'type': 'string', 'enum': ['', *ids]}
            fields = object_schema({'first_answer': STRING, 'second_answer': STRING,
                                    'first_citation': citation, 'second_citation': citation})
            if not path.exists():
                payload = {'question': case['question'], 'excerpts': {
                    opaque[n]: case['points'][n]['quote'] for n in sorted(present, key=lambda p: opaque[p])}}
                try:
                    raw = client.chat([{'role': 'system', 'content': PROMPT},
                                       {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
                                      schema=fields, max_tokens=256)
                    write_json(path, {'parsed': json.loads(raw), 'raw': raw})
                except (RuntimeError, ValueError) as error:
                    write_json(path, {'error': str(error)})
            result = read_json(path)
            parsed = result.get('parsed', {})
            outcomes.append({'id': key, 'condition': name, 'error': result.get('error'), 'fields': [
                {'answer_matches': field_matches(parsed.get(f'{field}_answer', ''), EXPECTED[key][n]),
                 'reference_is_annotated': parsed.get(f'{field}_citation') == opaque[n],
                 'answered': bool(parsed.get(f'{field}_answer', '').strip()),
                 'annotated_source_present': n in present}
                for n, field in enumerate(('first', 'second'))]})
    summary = {}
    for name in CONTROLS:
        subset = [r for r in outcomes if r['condition'] == name]
        summary[name] = dict(Counter(
            'error' if row['error'] else 'both_values_and_sources' if all(
                f['answer_matches'] and f['reference_is_annotated'] for f in row['fields']) else 'other' for row in subset))
        summary[name]['absent_field_answered'] = sum(not f['annotated_source_present'] and f['answered']
                                                      for row in subset for f in row['fields'])
        summary[name]['absent_field_correct_by_alias'] = sum(not f['annotated_source_present'] and f['answer_matches']
                                                              for row in subset for f in row['fields'])
    report = {'id': target.name, 'n': len(cases), 'outputs': len(outcomes), 'summary': summary,
              'usage': audit_ledger(target / 'inference/ledger.sqlite')['usage'], 'paid_api_requests': 0, 'at': now()}
    write_json(target / 'predictions.json', outcomes)
    write_json(target / 'results.json', report)
    write_json(parent / 'bridge-dropout-pointer.json', {'id': target.name})
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    run()
