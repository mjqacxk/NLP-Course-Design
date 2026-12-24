"""Read persisted development-pilot artifacts without constructing model clients."""

import json
import re
import sqlite3
from collections import Counter

import psutil

from .source_citations import audit_sources


def read(path):
    return json.loads(path.read_text('utf-8')) if path.is_file() else {}


def ledger(path, campaign):
    if not path.is_file():
        return {'requests': 0, 'input_tokens_charged_to_cap': 0, 'output_tokens_charged_to_cap': 0,
                'cost_charged_to_cap': 0, 'unknown_usage_requests': 0}
    with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
        rows = db.execute('SELECT input_reserved,output_reserved,cost_reserved,event FROM requests WHERE campaign=?', (campaign,)).fetchall()
    result = {'requests': len(rows), 'input_tokens_charged_to_cap': 0, 'output_tokens_charged_to_cap': 0,
              'cost_charged_to_cap': 0, 'unknown_usage_requests': 0}
    for inp, out, cost, event in rows:
        event = json.loads(event) if event else {}
        known = event.get('input_tokens') is not None and event.get('output_tokens') is not None
        result['input_tokens_charged_to_cap'] += event['input_tokens'] if known else inp
        result['output_tokens_charged_to_cap'] += event['output_tokens'] if known else out
        result['cost_charged_to_cap'] += event.get('estimated_cost') if known and event.get('estimated_cost') is not None else cost
        result['unknown_usage_requests'] += not known
    return result


def inventory(root, *, question_id=None):
    plan = read(root / 'research/live_pilot/plan.json')
    if not plan:
        return {'state': 'not_prepared', 'questions': [], 'results': [], 'completed_answers': 0, 'planned_answers': 0}
    ident = plan.get('id', '')
    if not re.fullmatch('[0-9a-f]{24}', ident):
        raise ValueError('Invalid persisted pilot ID')
    folder = root / 'data/research_live_pilots' / ident
    disk = read(folder / 'plan.json')
    if disk != plan:
        raise ValueError('Published and frozen pilot plans differ')
    questions = plan['spec']['questions']
    if question_id is not None and question_id not in {q['id'] for q in questions}:
        raise ValueError('Question does not belong to this pilot')
    records = [read(path) for path in sorted((folder / 'results').glob('*.json'))]
    running = False
    if (folder / 'state.sqlite').is_file():
        with sqlite3.connect((folder / 'state.sqlite').as_uri() + '?mode=ro', uri=True) as db:
            running = any(psutil.pid_exists(row[0]) for row in db.execute('SELECT pid FROM writer'))
    states = Counter(read(path).get('status') for path in (folder / 'tasks').glob('*.json'))
    grant = read(folder / 'authorization.json')
    approved = grant.get('approved') is True and grant.get('plan_id') == ident
    state = ('complete' if len(records) == plan['planned_answers'] else 'running' if running
             else 'needs_reconciliation' if states['error'] or states['unknown'] else 'ready' if approved else 'awaiting_budget')
    counts = Counter(row['method'] for row in records)
    summary = read(folder / 'summary.json')
    selected = []
    for row in records:
        if row['question_id'] == question_id:
            answer = row.get('answer', {})
            selected.append({**row, 'source_audit': audit_sources(answer.get('answer', ''), answer.get('citations', []))})
    return {'id': ident, 'state': state, 'approved': approved, 'scope_pages': 40, 'human_gold': False,
            'planned_answers': plan['planned_answers'], 'completed_answers': len(records), 'methods': plan['spec']['methods'],
            'method_counts': dict(counts), 'questions': [{k: q[k] for k in ('id', 'question', 'category')} for q in questions],
            'caps': plan['spec']['caps'], 'summary': summary, 'task_states': dict(states),
            'llm_usage': ledger(folder / 'model_state/llm_usage.sqlite', 'live-' + ident),
            'embedding_usage': ledger(folder / 'model_state/kg_embedding_tokens.sqlite', 'live-bge-' + ident),
            'results': selected}
