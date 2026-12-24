"""Read the single-primary reader confirmation without constructing providers."""

import json
import re


def read(path):
    return json.loads(path.read_text('utf-8')) if path.is_file() else {}


def inventory(root, question_id=None):
    protocol = read(root / 'research/reader_confirmation/protocol.json')
    if not protocol:
        return {'state': 'not_prepared', 'questions': [], 'results': [], 'completed_tasks': 0, 'planned_tasks': 0}
    ident = protocol['id']
    if not re.fullmatch('[0-9a-f]{24}', ident):
        raise ValueError('Invalid reader confirmation ID')
    folder = root / 'data/reader_confirmations' / ident
    if read(folder / 'protocol.json') != protocol:
        raise ValueError('Published reader confirmation protocol differs')
    questions = read(folder / 'questions.json') if (folder / 'questions.json').is_file() else []
    if question_id and question_id not in {q['id'] for q in questions}:
        raise ValueError('Question does not belong to reader confirmation')
    rows = [read(path) for path in (folder / 'results').glob('*.json')]
    summary = read(folder / 'summary.json')
    selected = None
    if question_id:
        selected = next(q for q in questions if q['id'] == question_id)
        selected = {**selected, 'reference': read(folder / 'references.json')[question_id]}
    return {'id': ident, 'state': 'complete' if summary.get('complete') else 'prepared' if questions else 'preparing',
            'completed_tasks': len(rows), 'planned_tasks': len(questions) * 2, 'local_requests': len(list((folder / 'requests').glob('*.json'))),
            'dataset': read(folder / 'dataset.json'), 'summary': summary,
            'questions': [{key: q[key] for key in ('id', 'question', 'type')} for q in questions],
            'selected': selected, 'results': [row for row in rows if row['question_id'] == question_id] if question_id else [],
            'paid_api_requests': 0, 'algorithm_novelty_claimed': False}
