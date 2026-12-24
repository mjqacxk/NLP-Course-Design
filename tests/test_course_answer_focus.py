import json

import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.course_answer import CourseAnswerService, parse_answer
from backend.main import create_app
from backend.source_focus import excerpt_for_question, focus_regions, locate_excerpt, text_hash
from backend.store import Store


def test_literal_focus_keeps_original_line_geometry_and_rejects_ambiguity():
    text = 'Use lower order\nto approximate high order.'
    metadata = {'ocr_render_scale': 1.25, 'ocr_boxes': [
        {'text': 'Use lower order', 'bbox': [[0, 0], [125, 0], [125, 25], [0, 25]]},
        {'text': 'to approximate high order.', 'bbox': [[0, 25], [125, 25], [125, 50], [0, 50]]}]}
    result = focus_regions(text, metadata, 'lower order to approximate high order.', 100, 100)
    assert result['state'] == 'matched' and len(result['regions']) == 2
    assert result['regions'][1]['y'] == 0.2
    assert text[result['span']['start']:result['span']['end']] == result['span']['text']
    assert locate_excerpt('same word / same word', 'same word') is None
    assert focus_regions(text, {}, 'lower order', 100, 100)['state'] == 'no_ocr_geometry'
    assert focus_regions(text, metadata, 'missing value', 100, 100)['regions'] == []


def test_repeated_term_locator_prefers_its_first_line_over_previous_clause():
    text = ('add smoothing: count words\nback-off: use lower order probabilities to\n'
            'approximate high order probabilities\nGood-Turing: unseen words\n'
            'Kneser-Ney: work with back-off, consider the\nhistory context of lower order')
    excerpt = excerpt_for_question(text, 'Back-off 的方向是什么？')
    assert excerpt.startswith('back-off:') and 'approximate high order' in excerpt


def test_answer_cannot_introduce_another_source_or_inline_id():
    evidence = [{'document_id': 'abc', 'page_start': 36, 'page_end': 36}]
    answer, citations = parse_answer(json.dumps({'answer': '用低阶近似高阶。[C1]', 'citations': ['C1']}), evidence)
    assert '[SOURCE document=abc pages=36-36]' in answer and citations == evidence
    for parsed in (
        {'answer': '结论[C2]', 'citations': ['C1']},
        {'answer': '[SOURCE document=other pages=1-1]', 'citations': ['C1']},
    ):
        with pytest.raises(ValueError):
            parse_answer(json.dumps(parsed), evidence)
    refusal, citations = parse_answer(json.dumps({'answer': '课件没有提供该信息。', 'citations': []}), evidence)
    assert '证据不足' in refusal and citations == []


def test_full_course_chat_persists_scope_and_existing_graph_path_stays_available(tmp_path, monkeypatch):
    from backend.answer_release import ReleasedCourseAnswerService
    monkeypatch.setenv('COURSE_DEMO_ENABLED', 'true')
    monkeypatch.setenv('MODEL_CALLS_ENABLED', 'false')
    monkeypatch.setattr(ReleasedCourseAnswerService, 'status', lambda self: {
        'available': True, 'published': True, 'reason': '', 'index': {'pages': 890}})

    async def local(self, question, **kwargs):
        await kwargs['on_stage']('generation', '[FIXTURE] 生成')
        return {'answer': '[FIXTURE] 课程资料中证据不足', 'citations': [], 'scope': {'kind': 'course_text_qa', 'pages': 890},
                'mode': 'course_text', 'method': 'local_bge_m3_text_answer', 'index_id': 'fixture',
                'timings': {'total_s': 0}, 'model': 'fixture', 'policy': 'fixture', 'answer_cache_hit': False,
                'usage_after': {'requests': 0}}

    from backend.answer_release import ReleasedCourseAnswerService
    monkeypatch.setattr(ReleasedCourseAnswerService, 'query', local)
    settings = Settings(root=tmp_path, data_dir=tmp_path / 'data')
    with TestClient(create_app(settings)) as client:
        response = client.post('/api/chat', json={'question': '测试问题', 'retrieval': 'course'})
        assert 'event: status' in response.text and 'event: done' in response.text
        start = json.loads(response.text.split('data: ', 1)[1].split('\n')[0])
        messages = client.get('/api/conversations/' + start['conversation_id']).json()
        assert messages[-1]['metadata']['scope']['pages'] == 890
        state = client.get('/api/models/status').json()
        assert state['index']['pages'] == 40
        assert state['embedding']['checked_at'] is None
        assert state['connection_probe'] == 'local_health_cache'


def test_source_version_mismatch_and_lean_page_directory(tmp_path, monkeypatch):
    monkeypatch.setenv('MODEL_CALLS_ENABLED', 'false')
    settings = Settings(root=tmp_path, data_dir=tmp_path / 'data')
    pdf_path = tmp_path / 'test.pdf'
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(pdf_path)
    store = Store(settings.data_dir)
    document = store.register(pdf_path)
    ident = document['id']
    store.execute("INSERT INTO pages VALUES (?,1,'标题',?,?)",
                  (ident, 'literal phrase', json.dumps({'printed_slide_number': 9})))
    with TestClient(create_app(settings)) as client:
        directory = client.get(f'/api/documents/{ident}/page-directory').json()
        assert directory == [{'page': 1, 'title': '标题', 'printed': 9}]
        assert client.get(f'/api/documents/{ident}/pages/1/focus', params={
            'quote': 'literal phrase', 'ocr_sha256': '0' * 64}).status_code == 409
        result = client.get(f'/api/documents/{ident}/pages/1/focus', params={
            'quote': 'literal phrase', 'ocr_sha256': text_hash('literal phrase')}).json()
        assert result['state'] == 'no_ocr_geometry' and not result['regions']
