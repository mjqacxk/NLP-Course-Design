"""Check whether the frozen retrieval difference reaches generated answers and citations."""

import copy
import json
from collections import Counter

from backend.course_answer import SYSTEM, parse_answer
from backend.course_text_index import CourseTextIndex, index_folder, read_json
from backend.text_baseline import pack_chunks
from research.expand_course_benchmark import load, page_key
from research.local_reproduction_client import ANSWER_SCHEMA, STRING, object_schema
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.verify_course_rounds import audit_ledger


METHODS = ('bge', 'rrf', 'split_dense')
CAPS = {'requests': 50, 'input_tokens': 409_600, 'output_tokens': 30_720}
JUDGE = (
    '根据课件片段、题目与必要得分点，逐份评审答案。只把答案明确、正确表达的事实标为命中。'
    '不能仅因关键词出现就判命中。两个事实都要求表达时，不接受只答一边。'
    '判 unsupported=true 当且仅当有重要事实缺乏所给参考原文支持。不要给模型名或排序。'
)


def response(client, question, evidence, cap):
    schema = copy.deepcopy(ANSWER_SCHEMA)
    ids = [f'C{i}' for i in range(1, len(evidence) + 1)]
    schema['properties']['citations']['items'] = {'type': 'string', 'enum': ids}
    payload = {'question': question, 'conversation_context': [],
               'evidence': [{'id': key, 'text': row['text']} for key, row in zip(ids, evidence, strict=True)]}
    raw = client.chat([{'role': 'system', 'content': SYSTEM},
                       {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}], schema=schema, max_tokens=cap)
    answer, citations = parse_answer(raw, evidence)
    return {'answer': answer, 'citations': [page_key(row) for row in citations], 'raw': raw}


def inspect(client, case, answers):
    names = sorted(answers, key=lambda method: content_hash([case['id'], method, 'anonymous']))
    labels = {f'A{i}': name for i, name in enumerate(names, 1)}
    fields = {f'P{i}': {'claim': p['claim'], 'quote': p['quote']} for i, p in enumerate(case['points'], 1)}
    verdict = object_schema({'supported_points': {'type': 'array', 'items': {'type': 'string', 'enum': list(fields)}},
                            'unsupported': {'type': 'boolean'}, 'reason': STRING})
    payload = {'question': case['question'], 'reference_points': fields,
               'answers': {key: answers[name].get('answer', '') for key, name in labels.items()}}
    raw = client.chat([{'role': 'system', 'content': JUDGE},
                       {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
                      schema=object_schema({key: verdict for key in labels}), max_tokens=510)
    return {'blind_labels': labels, 'judgments': {labels[key]: value for key, value in json.loads(raw).items()}, 'raw': raw}


def run():
    parent, old, _ = load()
    extension = parent / 'extension' / read_json(parent / 'extension-pointer.json')['id']
    dataset = extension / 'holdout-questions.json'
    cases = [r for r in read_json(dataset) if r['type'] == 'cross_chapter']
    retrieval = parent / 'decomposition_study' / read_json(parent / 'decomposition-confirmation-pointer.json')['id']
    result = read_json(retrieval / 'results.json')
    if result['selected'] != 'split_dense':
        raise ValueError('The fixed method differs from the chosen retrieval candidate')
    outcome_file = retrieval / 'outcomes.json'
    ranks = {(r['id'], r['method']): r['top5'] for r in read_json(outcome_file)}
    spec = {'dataset_sha256': sha256(dataset), 'retrieval_sha256': sha256(outcome_file),
            'retrieval_id': retrieval.name, 'methods': METHODS, 'prompt': SYSTEM, 'judge': JUDGE,
            'max_pages': 5, 'context_tokens': 2800, 'max_output': 500, 'model': 'qwen3-4b-q4km',
            'index': old['index'], 'index_ready_sha256': old['ready_sha256'], 'caps': CAPS, 'paid_api_requests': 0,
            'primary': 'All annotated physical reference pages in generated citations.',
            'secondary': 'Blinded same-weight judge necessary-point and unsupported-claim proxy. Keep paired failures.',
            'code_sha256': sha256(ROOT / 'research/course_decomposition_answers.py')}
    target = parent / 'decomposition_answers' / content_hash(spec)[:24]
    if not (target / 'protocol.json').exists():
        write_json(target / 'protocol.json', {'spec': spec, 'frozen_at': now()})
    directory = index_folder(ROOT, old['index'])
    if sha256(directory / 'ready.json') != spec['index_ready_sha256']:
        raise ValueError('Frozen index changed')
    index = CourseTextIndex(directory)
    source = {page_key(row): row for row in index.sources}
    client = LocalModelSession(target / 'inference', caps=CAPS)
    rows = []
    for case in cases:
        required = {page_key(row) for row in case['sources'].values()}
        answers = {}
        for method in sorted(METHODS, key=lambda name: content_hash([case['id'], name])):
            path = target / 'answers' / f"{case['id']}-{method}.json"
            if not path.exists():
                context, budget = pack_chunks([source[tuple(page)] for page in ranks[case['id'], method]], 2800, limit=5)
                try:
                    answer = response(client, case['question'], context, spec['max_output'])
                except (RuntimeError, ValueError) as error:
                    answer = {'error': str(error)}
                write_json(path, {**answer, 'packed': [page_key(row) for row in context], 'context': budget})
            answers[method] = read_json(path)
        judge_path = target / 'grades' / f"{case['id']}.json"
        if not judge_path.exists():
            try:
                grade = inspect(client, case, answers)
            except (RuntimeError, ValueError) as error:
                grade = {'error': str(error)}
            write_json(judge_path, grade)
        judge = read_json(judge_path).get('judgments', {})
        for method in METHODS:
            answer = answers[method]
            grade = judge.get(method)
            rows.append({'id': case['id'], 'method': method,
                'all_packed': required <= {tuple(key) for key in answer['packed']},
                'all_cited': required <= {tuple(key) for key in answer.get('citations', [])},
                'answer_error': answer.get('error'), 'grade_missing': grade is None,
                'all_points_by_judge': bool(grade and len(set(grade['supported_points'])) == len(case['points'])),
                'unsupported_by_judge': grade.get('unsupported') if grade else None})
        print(case['id'], flush=True)
    measures = ('all_packed', 'all_cited', 'all_points_by_judge', 'unsupported_by_judge', 'answer_error', 'grade_missing')
    summary = {m: {key: sum(bool(r[key]) for r in rows if r['method'] == m) for key in measures} for m in METHODS}
    paired = {}
    lookup = {(row['id'], row['method']): row['all_cited'] for row in rows}
    for control in METHODS[:-1]:
        paired[control] = dict(Counter('win' if lookup[r['id'], METHODS[-1]] > lookup[r['id'], control]
              else 'loss' if lookup[r['id'], METHODS[-1]] < lookup[r['id'], control] else 'tie' for r in cases))
    report = {'id': target.name, 'questions': len(cases), 'answer_tasks': len(rows), 'summary': summary,
              'citation_pairs': paired, 'usage': audit_ledger(target / 'inference/ledger.sqlite')['usage'],
              'paid_api_requests': 0, 'at': now()}
    write_json(target / 'predictions.json', rows)
    write_json(target / 'results.json', report)
    write_json(parent / 'decomposition-answers-pointer.json', {'id': target.name})
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    run()
