"""Read-only reconstruction of blinded AB/BA paper tables from raw outcomes."""

import argparse
import json
import re
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np

from research.paper_local_study import JUDGE_SCHEMA, JUDGE_SYSTEM, task_rows
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def method_win(winner, order):
    if winner == 'Tie':
        return .5
    if winner not in {'Answer 1', 'Answer 2'} or order not in {'AB', 'BA'}:
        raise ValueError('Invalid blinded judge identity or order')
    return float(winner == ('Answer 1' if order == 'AB' else 'Answer 2'))


def paired_cell(rows, *, planned=125):
    by_question = defaultdict(dict)
    for row in rows:
        qid, order = row['question_id'], row['order']
        if order in by_question[qid]:
            raise ValueError('Duplicate AB/BA judgment')
        by_question[qid][order] = row
    result = {'planned_questions': planned, 'complete_pairs': 0, 'failed_or_missing_pairs': planned,
              'order_conflicts': 0, 'criteria': {}}
    for metric in JUDGE_SCHEMA['properties']:
        points = []
        conflicts = 0
        for qid, orders in sorted(by_question.items()):
            if set(orders) != {'AB', 'BA'} or any(r['state'] != 'completed' or not r.get('judgment') for r in orders.values()):
                continue
            a = method_win(orders['AB']['judgment'][metric]['winner'], 'AB')
            b = method_win(orders['BA']['judgment'][metric]['winner'], 'BA')
            conflicts += a != b
            user = re.search(r'-u([1-5])-t', qid)
            if not user:
                raise ValueError('Question lacks its frozen generated-user cluster')
            points.append((user.group(1), (a + b) / 2))
        total = sum(value for _, value in points)
        groups = defaultdict(list)
        for user, value in points:
            groups[user].append(value)
        ci = None
        if len(points) == planned and len(groups) > 1:
            values = list(groups.values())
            sums = np.asarray([sum(group) for group in values])
            sizes = np.asarray(list(map(len, values)))
            draws = np.random.default_rng(20261106).integers(0, len(values), (5000, len(values)))
            ci = np.quantile(sums[draws].sum(axis=1) / sizes[draws].sum(axis=1), [.025, .975]).tolist()
        result['criteria'][metric] = {'paired_questions': len(points), 'observed_preference_rate': total / len(points) if points else None,
                  'planned_denominator_bounds': [total / planned, (total + planned - len(points)) / planned],
                  'order_conflicts': conflicts, 'user_clusters': len(groups), 'user_cluster_ci95': ci}
        if metric == 'Overall':
            result.update(complete_pairs=len(points), failed_or_missing_pairs=planned - len(points), order_conflicts=conflicts)
    return result


def verify_judge_receipt(folder, request, raw_response):
    endpoint = 'http://127.0.0.1:8777/v1/chat/completions'
    ident = content_hash([endpoint, request])
    path = folder / 'inference/requests' / (ident + '.json')
    with closing(sqlite3.connect((folder / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        row = db.execute('SELECT state,receipt_sha256 FROM requests WHERE id=?', (ident,)).fetchone()
    if not row or row[0] != 'success' or sha256(path) != row[1]:
        raise ValueError('Judge receipt is not a verified successful persistent request')
    value = read(path)
    if (value['id'] != ident or value['endpoint'] != endpoint or value['request_json'] != request
            or value['response_json']['choices'][0]['message']['content'] != raw_response):
        raise ValueError('Preference judgment differs from its recorded request or original model response')
    return row[1]


def recompute(folder):
    protocol = read(folder / 'protocol.json')
    if content_hash(protocol['spec'])[:24] != protocol['id']:
        raise ValueError('Paper protocol identity differs')
    if any(sha256(ROOT / name) != expected for name, expected in protocol['spec']['code_sha256'].items()):
        raise ValueError('Frozen paper experiment source changed')
    planned = {content_hash(row): row for row in task_rows()}
    rows, hashes = {}, {}
    for path in (folder / 'outcomes').glob('*.json'):
        body = planned.get(path.stem)
        if not body:
            raise ValueError('Unplanned paper result')
        value = read(path)
        if any(value.get(key) != item for key, item in body.items()) or value.get('state') not in {'completed', 'failed'}:
            raise ValueError('Paper result identity or terminal state differs')
        rows[path.stem], hashes[path.name] = value, sha256(path)
    groups = defaultdict(list)
    verified_judges = 0
    for key, value in rows.items():
        if value['kind'] != 'judge':
            continue
        body = planned[key]
        dependencies = [{'kind': 'answer', 'domain': body['domain'], 'question_id': body['question_id'],
                         'design': body['design'], 'method': method} for method in (body['method'], body['baseline'])]
        paths = [folder / 'outcomes' / (content_hash(item) + '.json') for item in dependencies]
        if not all(path.exists() for path in paths) or value['answer_result_sha256'] != [sha256(path) for path in paths]:
            raise ValueError('Judge answer dependencies differ from original outputs')
        if value['state'] == 'completed' and value.get('model_called'):
            inputs = read(folder / 'inputs' / (body['domain'] + '.json'))
            question = next(q['question'] for q in inputs['questions'] if q['id'] == body['question_id'])
            answers = [read(path)['answer'] for path in paths]
            if body['order'] == 'BA':
                answers.reverse()
            payload = {'question': question, 'Answer 1': answers[0], 'Answer 2': answers[1]}
            messages = [{'role': 'system', 'content': JUDGE_SYSTEM}, {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
            request = {'model': 'qwen3-4b-q4km', 'messages': messages, 'temperature': 0, 'seed': 20261106, 'max_tokens': 768,
                       'stream': False, 'chat_template_kwargs': {'enable_thinking': False},
                       'response_format': {'type': 'json_schema', 'json_schema': {'name': 'result', 'strict': True, 'schema': JUDGE_SCHEMA}}}
            verify_judge_receipt(folder, request, value['raw_response'])
            if json.loads(value['raw_response']) != value['judgment']:
                raise ValueError('Preference judgment differs from original model response')
            verified_judges += 1
        groups[(body['domain'], body['design'], body['method'], body['baseline'])].append(value)
    cells = []
    for domain, design, method, baseline in sorted({(row['domain'], row['design'], row['method'], row['baseline']) for row in planned.values() if row['kind'] == 'judge'}):
        cells.append({'domain': domain, 'design': design, 'method': method, 'baseline': baseline,
                      **paired_cell(groups[(domain, design, method, baseline)])})
    return {'id': folder.name, 'planned_tasks': len(planned), 'recorded_tasks': len(rows), 'complete': len(rows) == len(planned),
            'failed_tasks': sum(row['state'] == 'failed' for row in rows.values()), 'verified_preference_responses': verified_judges,
            'tables': cells, 'raw_result_hashes': hashes, 'recomputed_at': now(), 'model_requests': 0,
            'uncertainty_scope': 'generated-user cluster bootstrap conditional on each fixed corpus; preference rates are not factual accuracy or cross-domain generalization',
            'original_numeric_reproduction': False, 'analysis_source_sha256': sha256(Path(__file__))}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    pointer = read(ROOT / 'research/completion/paper_study_pointer.json')
    folder = ROOT / pointer['folder']
    result = recompute(folder)
    write_json(ROOT / 'research/completion/paper_recomputed_results.json', result)
    print(json.dumps({k: result[k] for k in ('id', 'planned_tasks', 'recorded_tasks', 'complete', 'failed_tasks', 'model_requests')}))
