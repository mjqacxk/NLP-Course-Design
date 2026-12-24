import json
import sqlite3

from research.paper_dispatch import plan
from research.paper_local_study import task_rows
from research.paper_protocol import content_hash


def board(tmp_path, *, ready=()):
    spec = {'code_sha256': {}}
    ident = content_hash(spec)[:24]
    base = tmp_path / 'data/reproduction_local/paper_studies' / ident
    base.mkdir(parents=True)
    (base / 'protocol.json').write_text(json.dumps({'id': ident, 'spec': spec}), encoding='utf-8')
    completion = tmp_path / 'research/completion'
    completion.mkdir(parents=True)
    (completion / 'paper_study_pointer.json').write_text(json.dumps({'id': ident}), encoding='utf-8')
    (completion / 'paper_questions_status.json').write_text(json.dumps({'domains': {domain: {'complete': True} for domain in ready}}), encoding='utf-8')
    for domain in ready:
        for name in (f'public_index_{domain}_graph', f'public_index_{domain}_dense', f'graphrag_public_{domain}'):
            (completion / (name + '.json')).write_text('{"complete":true,"id":"fixture-index"}', encoding='utf-8')
    with sqlite3.connect(base / 'tasks.sqlite') as db:
        db.execute('CREATE TABLE tasks(id TEXT PRIMARY KEY,state TEXT,body TEXT)')
        db.executemany('INSERT INTO tasks VALUES (?,\'pending\',?)', [(content_hash(row), json.dumps(row)) for row in task_rows()])
    return base


def test_dispatch_waits_for_full_domain_indexes_without_starting_models(tmp_path):
    board(tmp_path)
    result = plan(tmp_path)
    assert result['action'] is None and not result['complete']
    assert result['finished_tasks'] == 0 and result['planned_tasks'] == 17500


def test_ready_domain_dispatches_common_model_before_trained_rq(tmp_path):
    board(tmp_path, ready=('mix',))
    result = plan(tmp_path)
    assert result['action'] == {'command': 'answers', 'domain': 'mix', 'design': 'native',
                                'method': 'naive', 'model': 'primary', 'environment': 'main', 'limit': 8}


def test_rq_controlled_answers_wait_for_all_original_weight_paths(tmp_path):
    base = board(tmp_path, ready=('mix', 'agriculture', 'cs', 'legal'))
    with sqlite3.connect(base / 'tasks.sqlite') as db:
        for row in task_rows():
            if row['kind'] != 'answer' or row['method'] != 'rq_rag':
                db.execute('UPDATE tasks SET state=\'completed\' WHERE id=?', (content_hash(row),))
    first = plan(tmp_path)['action']
    assert first['method'] == 'rq_rag' and first['design'] == 'native' and first['model'] == 'rq'
    with sqlite3.connect(base / 'tasks.sqlite') as db:
        for row in task_rows():
            if row['kind'] == 'answer' and row['method'] == 'rq_rag' and row['design'] == 'native':
                db.execute('UPDATE tasks SET state=\'completed\' WHERE id=?', (content_hash(row),))
    next_action = plan(tmp_path)['action']
    assert next_action['method'] == 'rq_rag' and next_action['design'] == 'controlled' and next_action['model'] == 'primary'


def test_secondary_runtime_preflight_is_separate_from_formal_paper_slots(tmp_path):
    board(tmp_path)
    completion = tmp_path / 'research/completion'
    (completion / 'queue_extensions.json').write_text('{"secondary_reader_preflight_enabled":true}', encoding='utf-8')
    (completion / 'secondary_reader_preflight.json').write_text('{"state":"prepared","planned":6}', encoding='utf-8')
    result = plan(tmp_path)
    assert result['planned_tasks'] == 17500 and result['finished_tasks'] == 0
    assert result['action']['command'] == 'secondary_preflight' and result['action']['model'] == 'secondary'
    assert result['action']['limit'] == 6


def test_finishing_answers_and_judges_does_not_skip_the_legal_update_experiment(tmp_path):
    base = board(tmp_path, ready=('mix', 'agriculture', 'cs', 'legal'))
    with sqlite3.connect(base / 'tasks.sqlite') as db:
        db.execute('UPDATE tasks SET state=\'completed\'')
    completion = tmp_path / 'research/completion'
    (completion / 'queue_extensions.json').write_text('{"legal_incremental_enabled":true}', encoding='utf-8')
    (completion / 'legal_incremental_status.json').write_text('{"complete":false}', encoding='utf-8')
    result = plan(tmp_path)
    assert result['formal_tasks_complete'] and not result['complete']
    assert result['action']['command'] == 'legal_advance' and result['action']['limit'] == 4
