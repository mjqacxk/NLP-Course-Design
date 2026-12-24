import json
import sqlite3
from collections import Counter

import pytest

from research.paper_local_study import input_lock, reconcile_outcome, task_rows
from research.paper_protocol import content_hash


def test_full_paper_task_denominators_include_all_methods_orders_and_supplement():
    rows = list(task_rows())
    assert len(rows) == len({content_hash(row) for row in rows}) == 17500
    assert Counter((r['kind'], r['design']) for r in rows) == {
        ('answer', 'native'): 4000, ('answer', 'controlled'): 2500,
        ('judge', 'native'): 7000, ('judge', 'controlled'): 4000}
    assert all(sum(r['question_id'] == qid and r['kind'] == 'answer' and r['design'] == 'native' for r in rows) == 8
               for qid in {r['question_id'] for r in rows})


def test_resume_reconciles_committed_result_without_reissuing_or_rewriting_it(tmp_path):
    body = {'kind': 'answer', 'domain': 'mix', 'question_id': 'q', 'design': 'native', 'method': 'naive'}
    path = tmp_path / 'outcome.json'
    path.write_text(json.dumps({**body, 'state': 'completed', 'answer': 'Stored actual result'}), encoding='utf-8')
    original = path.read_bytes()
    with sqlite3.connect(tmp_path / 'tasks.sqlite') as db:
        db.execute('CREATE TABLE tasks(id TEXT PRIMARY KEY,state TEXT,outcome_path TEXT)')
        db.execute('INSERT INTO tasks VALUES (?,\'pending\',NULL)', (content_hash(body),))
    reconcile_outcome(tmp_path, body, path)
    with sqlite3.connect(tmp_path / 'tasks.sqlite') as db:
        assert db.execute('SELECT state FROM tasks').fetchone()[0] == 'completed'
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match='outcome identity'):
        reconcile_outcome(tmp_path, {**body, 'method': 'hyde'}, path)


def test_formal_answers_refuse_an_unfinished_question_grid_before_any_model(tmp_path, monkeypatch):
    from research import paper_local_study
    monkeypatch.setattr(paper_local_study, 'ROOT', tmp_path)
    folder = tmp_path / 'experiment'
    folder.mkdir()
    with pytest.raises(ValueError, match='Complete the125-question domain grid'):
        input_lock(folder, {'question_generation_folder': 'not-ready'}, 'mix')


def test_native_failure_message_cannot_become_a_successful_paper_answer():
    from research.paper_local_study import native_graph_answer
    raw = {'status': 'failure', 'message': '[FIXTURE] query failed', 'llm_response': {'content': '[FIXTURE] failure text'}}
    with pytest.raises(ValueError, match='Native LightRAG query failed'):
        native_graph_answer(raw)


@pytest.mark.asyncio
async def test_failed_judge_is_persisted_once_and_stops_the_batch(tmp_path, monkeypatch):
    from research import paper_local_study as study
    qid = 'mix-u1-t1-q1'
    body = {'kind': 'judge', 'domain': 'mix', 'question_id': qid, 'design': 'native',
            'method': 'lightrag', 'baseline': 'naive', 'order': 'AB'}
    for method in ('lightrag', 'naive'):
        task = {'kind': 'answer', 'domain': 'mix', 'question_id': qid, 'design': 'native', 'method': method}
        path = tmp_path / 'outcomes' / (content_hash(task) + '.json')
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({**task, 'state': 'completed', 'answer': '[FIXTURE] answer'}), encoding='utf-8')
    with sqlite3.connect(tmp_path / 'tasks.sqlite') as db:
        db.execute('CREATE TABLE tasks(id TEXT PRIMARY KEY,kind TEXT,domain TEXT,design TEXT,state TEXT,body TEXT,outcome_path TEXT)')
        db.execute('INSERT INTO tasks VALUES (?,?,?,?,?,?,NULL)',
                   (content_hash(body), 'judge', 'mix', 'native', 'pending', json.dumps(body)))

    class FailedClient:
        failures = 0
        calls = 0

        def __init__(self, *args, **kwargs):
            pass

        def stats(self):
            return {'states': {'failed': self.failures}}

        def chat(self, *args, **kwargs):
            self.calls += 1
            self.failures += 1
            raise RuntimeError('[FIXTURE] transport failure')

    client = FailedClient()
    monkeypatch.setattr(study, 'input_lock', lambda *args: {'questions': [{'id': qid, 'question': '[FIXTURE] question?'}]})
    monkeypatch.setattr(study, 'require_model', lambda *args: None)
    monkeypatch.setattr(study, 'LocalModelSession', lambda *args, **kwargs: client)
    with pytest.raises(RuntimeError, match='failed or unknown judge request was retained'):
        await study.judges(tmp_path, {}, 'mix', 'native', 8)
    result = json.loads((tmp_path / 'outcomes' / (content_hash(body) + '.json')).read_text('utf-8'))
    assert result['state'] == 'failed' and result['usage_after']['states']['failed'] == 1
    assert client.calls == 1
    with sqlite3.connect(tmp_path / 'tasks.sqlite') as db:
        assert db.execute('SELECT state FROM tasks').fetchone()[0] == 'failed'
