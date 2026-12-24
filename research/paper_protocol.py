"""Offline contracts for the paper's synthetic question grid and AB/BA comparisons.

This module neither approves course Gold nor sends model requests.
"""

import hashlib
import json
from itertools import product

METHODS = ('naive', 'rq_rag', 'hyde', 'graphrag', 'lightrag')
DIMENSIONS = ('Comprehensiveness', 'Diversity', 'Empowerment', 'Overall Winner')


def content_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def validate_question_grid(records):
    if len(records) != 125:
        raise ValueError('Paper-domain question grid requires exactly 125 questions')
    expected = set(product(range(1, 6), repeat=3))
    positions, questions, ids = set(), set(), set()
    for row in records:
        position = (row.get('user'), row.get('task'), row.get('slot'))
        question = row.get('question', '')
        normalized = ' '.join(question.casefold().split()) if isinstance(question, str) else ''
        if not isinstance(row.get('id'), str) or not row['id'] or row['id'] in ids or not normalized:
            raise ValueError('Question ID or text missing/duplicated')
        if position not in expected or position in positions or normalized in questions:
            raise ValueError('Question grid position or question duplicated/invalid')
        positions.add(position)
        questions.add(normalized)
        ids.add(row['id'])
    if positions != expected:
        raise ValueError('Incomplete user/task/question grid')
    return content_hash(records)


def pairwise_tasks(questions, answers, template):
    """Align by ID and text hash; both orders get independent, traceable tasks."""
    version = validate_question_grid(questions)
    q_by_id = {row['id']: row for row in questions}
    indexed = {}
    for row in answers:
        key = (row.get('method'), row.get('question_id'))
        if key in indexed or key[0] not in METHODS or key[1] not in q_by_id:
            raise ValueError('Answer identity duplicated or outside the question/method grid')
        if row.get('status') != 'success' or not isinstance(row.get('answer'), str) or not row['answer'].strip():
            raise ValueError('Unsuccessful/missing answers must stay in reliability records; no silent judging subset')
        if row.get('question_sha256') != content_hash(q_by_id[key[1]]['question']):
            raise ValueError('Answer question content does not match the frozen question')
        indexed[key] = row
    if set(indexed) != set(product(METHODS, q_by_id)):
        raise ValueError('Incomplete answer grid; refusing zip truncation')
    tasks = []
    for q in questions:
        for baseline in METHODS[:-1]:
            for order in ((baseline, 'lightrag'), ('lightrag', baseline)):
                values = [indexed[(method, q['id'])]['answer'] for method in order]
                task = {'dataset_version': version, 'question_id': q['id'], 'baseline': baseline,
                        'order': list(order), 'answer_sha256': [content_hash(value) for value in values],
                        'dimensions': list(DIMENSIONS),
                        'prompt': template.format(query=q['question'], answer1=values[0], answer2=values[1])}
                task['id'] = content_hash(task)[:24]
                tasks.append(task)
    return tasks


def parse_judgment(task, output):
    result = json.loads(output) if isinstance(output, str) else output
    if not isinstance(result, dict):
        raise ValueError('Judge output must be an object')
    winners = {}
    for dimension in DIMENSIONS:
        row = result.get(dimension)
        if (not isinstance(row, dict) or row.get('Winner') not in {'Answer 1', 'Answer 2'}
                or not isinstance(row.get('Explanation'), str) or not row['Explanation'].strip()):
            raise ValueError('Missing/invalid judge dimension: ' + dimension)
        winners[dimension] = task['order'][int(row['Winner'][-1]) - 1]
    return {'task_id': task['id'], 'question_id': task['question_id'], 'baseline': task['baseline'],
            'order': task['order'], 'winners': winners, 'raw': result}
