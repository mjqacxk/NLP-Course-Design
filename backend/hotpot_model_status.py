"""Read the isolated public-model pilot, never instantiate provider clients."""

import json
import re
import sqlite3

import psutil

from .live_pilot_status import ledger


def read(path):
    return json.loads(path.read_text('utf-8')) if path.is_file() else {}


def inventory(root, question_id=None):
    plan = read(root / 'research/hotpot_model_pilot/plan.json')
    if not plan:
        return {'state': 'not_prepared', 'completed_answers': 0, 'planned_answers': 0, 'questions': [], 'results': []}
    ident = plan['id']
    if not re.fullmatch('[0-9a-f]{24}', ident):
        raise ValueError('Invalid persisted model-pilot ID')
    folder = root / 'data/hotpot_model_pilots' / ident
    if read(folder / 'plan.json') != plan:
        raise ValueError('Published and frozen model-pilot plans differ')
    questions = read(folder / 'questions.json')
    if question_id and question_id not in {row['id'] for row in questions}:
        raise ValueError('Question does not belong to the public-model pilot')
    rows = [read(path) for path in sorted((folder / 'results').glob('*.json'))]
    summary = read(folder / 'summary.json')
    active = False
    if (folder / 'state.sqlite').is_file():
        with sqlite3.connect((folder / 'state.sqlite').as_uri() + '?mode=ro', uri=True) as db:
            active = any(psutil.pid_exists(row[0]) for row in db.execute('SELECT pid FROM writer'))
    approved = read(folder / 'authorization.json').get('approved') is True
    state = ('complete' if len(rows) == plan['planned_answers'] else 'running' if active
             else 'stopped_or_pending' if approved else 'awaiting_budget')
    selected = None
    if question_id:
        selected = next(row for row in questions if row['id'] == question_id)
        reference = read(folder / 'references.json')[question_id]
        selected = {**selected, 'reference': reference}
    scored = (read(folder / 'scored_answers.json') or []) if question_id else []
    score_map = {(row['question_id'], row['method']): row for row in scored}
    return {'state': state, 'id': ident, 'plan_hash': plan['plan_hash'], 'completed_answers': len(rows),
            'successful_answer_records': sum(not row.get('execution_error') for row in rows),
            'failed_method_tasks': sum(bool(row.get('execution_error')) for row in rows),
            'failed_graphs': len(list((folder / 'failed_graphs').glob('*.json'))),
            'planned_answers': plan['planned_answers'], 'completed_graphs': len(list((folder / 'graphs').glob('*/completed.json'))),
            'planned_graphs': plan['questions'], 'caps': plan['config']['caps'], 'summary': summary,
            'llm_usage': ledger(folder / 'model_state/llm_usage.sqlite', 'hotpot-' + ident),
            'embedding_usage': ledger(folder / 'model_state/kg_embedding_tokens.sqlite', 'hotpot-bge-' + ident),
            'questions': [{key: q[key] for key in ('id', 'question', 'type')} for q in questions],
            'selected': selected, 'results': [{**row, 'scores': score_map.get((row['question_id'], row['method']))}
                                            for row in rows if row['question_id'] == question_id] if question_id else [],
            'course_gold': False, 'original_paper_reproduction_complete': False}
