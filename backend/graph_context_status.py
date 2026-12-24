"""Read graph-context development artifacts without invoking model services."""

import json
import re
import sqlite3

import psutil

from .live_pilot_status import ledger


def read(path):
    return json.loads(path.read_text('utf-8')) if path.is_file() else {}


def inventory(root, question_id=None):
    plan = read(root / 'research/graph_context/plan.json')
    if not plan:
        return {'state': 'not_prepared', 'completed_tasks': 0, 'planned_tasks': 0, 'questions': [], 'results': []}
    ident = plan['id']
    parent_id = plan['spec']['config']['parent_pilot']
    if any(not re.fullmatch('[0-9a-f]{24}', value) for value in (ident, parent_id)):
        raise ValueError('Invalid persisted graph-context ID')
    folder = root / 'data/graph_context_studies' / ident
    if read(folder / 'plan.json') != plan:
        raise ValueError('Published and frozen graph-context plans differ')
    parent = root / 'data/hotpot_model_pilots' / parent_id
    questions = read(parent / 'questions.json')
    if question_id and question_id not in {q['id'] for q in questions}:
        raise ValueError('Question does not belong to this context study')
    results = [read(path) for path in sorted((folder / 'results').glob('*.json'))]
    active = False
    if (folder / 'state.sqlite').is_file():
        with sqlite3.connect((folder / 'state.sqlite').as_uri() + '?mode=ro', uri=True) as db:
            active = any(psutil.pid_exists(row[0]) for row in db.execute('SELECT pid FROM writer'))
    approved = read(folder / 'authorization.json').get('approved') is True
    state = ('complete' if len(results) == plan['planned_method_tasks'] else 'running' if active
             else 'stopped_or_pending' if approved else 'awaiting_budget')
    selected, selected_results, contexts = None, [], []
    if question_id:
        question = next(q for q in questions if q['id'] == question_id)
        selected = {**question, 'reference': read(parent / 'references.json')[question_id]}
        selected_results = [row for row in results if row['question_id'] == question_id]
        for method in ('lightrag_full', 'bge', 'hyde'):
            selected_results.append(read(parent / 'results' / (question_id + '-' + method + '.json')))
        contexts = [{**{key: task[key] for key in ('method', 'evidence')}, 'graph': json.loads(task['prompt'])['graph']}
                    for task in read(folder / 'tasks_manifest.json') if task['question_id'] == question_id and 'prompt' in task]
    return {'id': ident, 'state': state, 'completed_tasks': len(results), 'planned_tasks': plan['planned_method_tasks'],
            'caps': plan['spec']['config']['caps'], 'summary': read(folder / 'summary.json'),
            'packing': read(root / 'research/graph_context/offline_packing.json'),
            'llm_usage': ledger(folder / 'model_state/llm_usage.sqlite', 'graph-packing-' + ident),
            'questions': [{key: q[key] for key in ('id', 'question', 'type')} for q in questions],
            'selected': selected, 'results': selected_results, 'contexts': contexts, 'independent_test': False}
