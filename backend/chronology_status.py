"""Read the independently frozen local chronology repair experiment."""

import json
import re


def read(path):
    return json.loads(path.read_text('utf-8')) if path.is_file() else {}


def inventory(root, question_id=None):
    protocol = read(root / 'research/chronology/protocol.json')
    if not protocol:
        return {'state': 'not_prepared', 'completed_tasks': 0, 'planned_tasks': 0, 'questions': [], 'results': []}
    ident = protocol['id']
    if not re.fullmatch('[0-9a-f]{24}', ident):
        raise ValueError('Invalid chronology protocol ID')
    folder = root / 'data/chronology_studies' / ident
    if read(folder / 'protocol.json') != protocol:
        raise ValueError('Published chronology protocol differs')
    questions = read(folder / 'questions.json') if (folder / 'questions.json').is_file() else []
    if question_id and question_id not in {question['id'] for question in questions}:
        raise ValueError('Question does not belong to chronology study')
    rows = [read(path) for path in (folder / 'results').glob('*.json')]
    summary = read(folder / 'summary.json')
    selected = None
    if question_id:
        selected = next(row for row in questions if row['id'] == question_id)
        selected = {**selected, 'reference': read(folder / 'references.json')[question_id]}
    return {'id': ident, 'state': 'complete' if summary.get('complete') else 'prepared' if questions else 'preparing',
            'completed_tasks': len(rows), 'planned_tasks': len(questions) * 4, 'dataset': read(folder / 'dataset_manifest.json'),
            'summary': summary, 'local_requests': len(list((folder / 'requests').glob('*.json'))), 'paid_api_requests': 0,
            'questions': [{key: q[key] for key in ('id', 'question', 'type')} for q in questions],
            'selected': selected, 'results': [row for row in rows if row['question_id'] == question_id] if question_id else [],
            'original_paper_reproduction_complete': False}
