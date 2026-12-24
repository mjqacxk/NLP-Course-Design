"""Readonly inventory for the larger, multiplicity-controlled local study."""

import json
import re


def read(path):
    return json.loads(path.read_text('utf-8')) if path.is_file() else {}


def inventory(root, question_id=None):
    protocol = read(root / 'research/large_study/protocol.json')
    if not protocol:
        return {'state': 'not_prepared', 'dataset': {}, 'summary': {}, 'questions': [], 'results': [], 'progress': {}}
    ident = protocol['id']
    if not re.fullmatch('[0-9a-f]{24}', ident):
        raise ValueError('Invalid larger study ID')
    folder = root / 'data/large_local_studies' / ident
    if read(folder / 'protocol.json') != protocol:
        raise ValueError('Published and frozen larger study protocols differ')
    questions = read(folder / 'questions.json') if (folder / 'questions.json').is_file() else []
    if question_id and question_id not in {q['id'] for q in questions}:
        raise ValueError('Question does not belong to the larger study')
    selected, results = None, []
    if question_id:
        selected = next(q for q in questions if q['id'] == question_id)
        selected = {**selected, 'reference': read(folder / 'references.json')[question_id]}
        for cohort in ('primary', 'secondary'):
            results += [{**read(path), 'cohort': cohort} for path in (folder / cohort / 'results').glob(question_id + '-*.json')]
    summary = read(folder / 'summary.json')
    progress = {cohort: len(list((folder / cohort / 'results').glob('*.json'))) for cohort in ('primary', 'secondary')}
    diagnostics = read(folder / 'diagnostics/summary.json')
    accounting = read(folder / 'accounting.json')
    simple_control = read(folder / 'simple_control_analysis.json').get('contextual_minus_exact_answer')
    if simple_control:
        simple_control = {key: value for key, value in simple_control.items() if key != 'per_question'}
    complete = bool(summary and all(row['complete'] for row in summary['cohorts'].values()) and diagnostics.get('complete'))
    return {'id': ident, 'state': 'complete' if complete else 'running_or_pending' if questions else 'preparing',
            'dataset': read(folder / 'dataset.json'), 'summary': summary, 'progress': progress, 'diagnostics': diagnostics,
            'simple_control': simple_control, 'formatting': accounting.get('formatting', {}),
            'course_check': read(folder / 'course/summary.json'),
            'local_requests': len(list((folder / 'inference').glob('**/requests/*.json'))), 'paid_api_requests': 0,
            'questions': [{key: q[key] for key in ('id', 'question', 'type')} for q in questions],
            'selected': selected, 'results': results, 'reference_origin': 'publisher_human_annotation',
            'scope': protocol['spec']['config']['interpretation']}
