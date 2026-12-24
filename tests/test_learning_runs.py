import asyncio
import json

import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.chat_runs import ChatRuns
from backend.config import Settings
from backend.course_answer import CourseAnswerService
from backend.answer_release import ReleasedCourseAnswerService
from backend.main import create_app
from backend.source_focus import text_hash
from backend.store import Store


def answer():
    return {'answer': '[FIXTURE] 证据不足', 'citations': [], 'scope': {'kind': 'course_text_qa', 'pages': 890},
            'mode': 'course_text', 'method': 'fixture', 'index_id': 'fixture', 'timings': {},
            'model': 'fixture', 'policy': 'fixture', 'answer_cache_hit': False, 'usage_after': {'requests': 0}}


def test_request_id_deduplicates_messages_and_rejects_different_question(tmp_path, monkeypatch):
    monkeypatch.setattr(CourseAnswerService, 'status', lambda self: {'available': True})
    calls = []

    async def query(self, question, **kwargs):
        calls.append(question)
        return answer()

    monkeypatch.setattr(ReleasedCourseAnswerService, 'query', query)
    with TestClient(create_app(Settings(root=tmp_path, data_dir=tmp_path / 'data'))) as client:
        body = {'question': '[FIXTURE] 测试问题', 'retrieval': 'course', 'request_id': 'a' * 32}
        for _ in range(2):
            response = client.post('/api/chat', json=body)
            assert 'event: done' in response.text
        assert len(calls) == 1
        row = client.get('/api/chat-runs/' + 'a' * 32).json()
        assert row['state'] == 'completed'
        assert len(client.get('/api/conversations/' + row['conversation_id']).json()) == 2
        assert client.post('/api/chat', json={**body, 'question': '另一问题'}).status_code == 409
        monkeypatch.setattr(CourseAnswerService, 'status', lambda self: {'available': False, 'reason': 'fixture offline'})
        assert 'event: done' in client.post('/api/chat', json=body).text


@pytest.mark.asyncio
async def test_disconnected_consumer_does_not_lose_background_result(tmp_path):
    class Service:
        def status(self):
            return {'available': True}

        async def query(self, question, **kwargs):
            await asyncio.sleep(0)
            return answer()
    store = Store(tmp_path)
    tasks = set()
    manager = ChatRuns(store, Service(), tasks)
    prepared = manager.start('b' * 32, '[FIXTURE] 问题', None)
    stream = manager.stream(prepared)
    await anext(stream)
    await stream.aclose()
    await asyncio.gather(*tasks)
    assert manager.get('b' * 32)['state'] == 'completed'
    assert store.rows("SELECT count(*) AS n FROM messages WHERE role='assistant'")[0]['n'] == 1


def test_history_and_bookmark_keep_evidence_versions(tmp_path):
    settings = Settings(root=tmp_path, data_dir=tmp_path / 'data')
    path = tmp_path / 'fixture.pdf'
    with pymupdf.open() as doc:
        doc.new_page()
        doc.save(path)
    store = Store(settings.data_dir)
    doc = store.register(path)
    store.execute("INSERT INTO pages VALUES (?,1,'标题','literal evidence','{}')", (doc['id'],))
    store.execute("INSERT INTO conversations VALUES ('c','旧标题','2026-01-01')")
    store.execute("INSERT INTO messages(conversation_id,role,content,metadata,created_at) VALUES ('c','assistant','正文关键词',?,'2026-01-01')", (json.dumps({'citations': [{'document_id': doc['id'], 'page_start': 1}]}),))
    with TestClient(create_app(settings)) as client:
        assert client.get('/api/learning/history?q=正文关键词').json()[0]['id'] == 'c'
        assert client.patch('/api/learning/history/c', json={'title': '新标题'}).json()['title'] == '新标题'
        assert client.get('/api/learning/history/c/export').json()['messages'][0]['metadata']['citations'][0]['page_start'] == 1
        payload = {'document_id': doc['id'], 'page_start': 1, 'ocr_sha256': text_hash('literal evidence')}
        for _ in range(2):
            assert client.post('/api/learning/bookmarks', json=payload).status_code == 200
        assert len(client.get('/api/learning/bookmarks').json()) == 1
        store.execute("UPDATE pages SET text='changed' WHERE document_id=?", (doc['id'],))
        assert client.get('/api/learning/bookmarks').json()[0]['stale']
        assert client.post('/api/learning/bookmarks', json=payload).status_code == 409
