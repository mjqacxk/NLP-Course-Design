import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.course_demo import CourseDemo
from backend.reviewed_course import ReviewedCourseDemo
from backend.main import create_app
from research.reproduction_io import write_json


def test_empty_course_evidence_refuses_without_calling_the_reader(tmp_path):
    target = tmp_path / 'index'
    write_json(target / 'sources.json', [])
    service = CourseDemo(tmp_path, enabled=True)
    service.get = AsyncMock(return_value=(None, target))
    service.lexical = lambda *args: []

    class UnusedReader:
        def stats(self):
            return {'requests': 0}

        def chat(self, *args, **kwargs):
            raise AssertionError('A missing-source answer must not invoke a model')

    service.client = UnusedReader()
    result = asyncio.run(service.query('未入库的课程内容是什么？', method='bm25'))
    assert '证据不足' in result['answer'] and result['citations'] == []
    assert result['usage_before'] == result['usage_after']


def test_course_chat_uses_the_local_route_with_cloud_calls_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv('MODEL_CALLS_ENABLED', 'false')
    monkeypatch.setenv('EMBEDDING_CALLS_ENABLED', 'false')
    monkeypatch.setenv('COURSE_DEMO_ENABLED', 'true')
    calls = []

    async def local(self, question, **kwargs):
        calls.append((question, kwargs))
        return {'answer': '[FIXTURE] 课程资料中证据不足', 'citations': [], 'scope': {'pages': 40},
                'mode': kwargs['mode'], 'method': kwargs['method'], 'index_id': 'fixture',
                'elapsed_s': 0, 'model': '[FIXTURE] local', 'usage_after': {'requests': 0}}

    monkeypatch.setattr(ReviewedCourseDemo, 'query', local)
    monkeypatch.setattr(ReviewedCourseDemo, 'status', lambda self: {
        'enabled': True, 'ready': True, 'embedding_model': '[FIXTURE] BGE', 'model': '[FIXTURE] Qwen'})
    settings = Settings(root=tmp_path, data_dir=tmp_path / 'data')
    with TestClient(create_app(settings)) as client:
        response = client.post('/api/chat', json={'question': 'NLP是什么？', 'retrieval': 'lightrag', 'mode': 'hybrid'})
        assert response.status_code == 200 and 'event: done' in response.text
        assert len(calls) == 1 and calls[0][1]['method'] == 'fusion'
        assert calls[0][1]['verify_short_facts'] is True
        assert not settings.enabled and not settings.embed_enabled
        response = client.post('/api/chat', json={'question': 'NLP是什么？', 'retrieval': 'lightrag',
                                                'mode': 'hybrid', 'course_method': 'lightrag'})
        assert response.status_code == 200 and calls[-1][1]['method'] == 'lightrag'
        response = client.post('/api/chat', json={'question': 'NLP是什么？', 'retrieval': 'semantic'})
        assert response.status_code == 200 and 'event: done' in response.text
        assert calls[-1][1]['method'] == 'bge' and calls[-1][1]['search_only']
        assert '"mode": "semantic_search"' in response.text and '"kind": "semantic_index"' in response.text
        assert client.get('/api/stats').status_code == 200
        assert client.get('/api/documents').json() == []


def test_local_comparison_endpoint_requires_explicit_demo_profile(tmp_path):
    settings = Settings(root=tmp_path, data_dir=tmp_path / 'data')
    settings.course_demo_enabled = False
    with TestClient(create_app(settings)) as client:
        assert client.post('/api/course-demo/query', json={'question': 'NLP是什么？'}).status_code == 409


def test_course_initialism_recovers_literal_source_and_refuses_conflict(tmp_path):
    def source(chunk_id, page, text):
        return {'chunk_id': chunk_id, 'document_id': 'a' * 24, 'page_start': page, 'page_end': page, 'text': text}

    unrelated = source('unrelated', 65, 'NLP 研究内容包括形态学、语法学与语义学。')
    definition = source('definition', 44, 'Natural Language Processing (NLP) is an area of computer science.')
    conflict = source('conflict', 45, 'Nonlinear Programming is also written (NLP). NLP (Non Linear Programming).')
    target = tmp_path / 'index'
    write_json(target / 'sources.json', [unrelated, definition, conflict])
    rag = SimpleNamespace(aquery_data=AsyncMock(return_value={'data': {'chunks': [unrelated]}}),
                          chunks_vdb=SimpleNamespace(query=AsyncMock(return_value=[{'id': 'unrelated'}])))
    service = CourseDemo(tmp_path, enabled=True)
    service.get = AsyncMock(return_value=(rag, target))
    service.client = SimpleNamespace(stats=lambda: {'requests': 0})
    service.lexical = lambda *_: ['unrelated', 'definition']

    result = asyncio.run(service.query('NLP 的英文全称是什么？', method='lightrag', verify_short_facts=True))
    assert 'Natural Language Processing' in result['answer']
    assert [row['page_start'] for row in result['citations']] == [44]
    assert result['grounding']['state'] == 'verified_definition'

    service.lexical = lambda *_: ['unrelated', 'definition', 'conflict']
    result = asyncio.run(service.query('NLP 的英文全称是什么？', method='lightrag', verify_short_facts=True))
    assert '证据不足' in result['answer'] and result['citations'] == []
    assert result['grounding']['state'] == 'conflicting_definitions'
