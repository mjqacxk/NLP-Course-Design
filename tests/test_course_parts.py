from types import SimpleNamespace

import pytest

from backend.answer_release import ReleasedCourseAnswerService
from backend.course_parts import CoursePartsAnswerService


@pytest.mark.asyncio
async def test_explicit_parts_retain_independent_source_bindings(monkeypatch, tmp_path):
    calls = []

    async def answer(self, question, **kwargs):
        calls.append(question)
        n = len(calls)
        row = {'document_id': f'd{n}', 'page_start': n, 'page_end': n}
        return {'answer': f'answer {n}', 'index_id': 'snapshot', 'evidence': [row], 'citations': [row],
                'timings': {'total_s': 0.1}, 'answer_cache_hit': False, 'usage_after': {'requests': n}}

    monkeypatch.setattr(ReleasedCourseAnswerService, 'query', answer)
    result = await CoursePartsAnswerService(tmp_path, None).query('（1）什么是分词？\n（2）什么是词向量？')
    assert calls == ['什么是分词？', '什么是词向量？']
    assert result['answer'] == '（1）answer 1\n\n（2）answer 2'
    assert [row['document_id'] for row in result['citations']] == ['d1', 'd2']


@pytest.mark.asyncio
async def test_requested_missing_page_cannot_receive_neighbor_citation(tmp_path):
    index = SimpleNamespace(sources=[{'name': 'lec1.pdf', 'document_id': 'doc', 'page_start': 8}],
                            visible_scope=lambda allowed: {'id': 'snapshot', 'pages': 1})
    text = SimpleNamespace(index=lambda: index, allowed=lambda idx: {'doc'})
    result = await CoursePartsAnswerService(tmp_path, text).query('请引用《lec1.pdf》PDF物理第9页的原文，仅使用这一页。')
    assert '证据不足' in result['answer']
    assert result['citations'] == [] and result['usage_after']['requests'] == 0


@pytest.mark.asyncio
async def test_document_scope_excludes_explicit_page_from_different_lecture(tmp_path):
    index = SimpleNamespace(sources=[{'name': 'B.pdf', 'document_id': 'b', 'page_start': 1}],
                            visible_scope=lambda allowed: {'id': 'v1'})
    base = SimpleNamespace(index=lambda: index, allowed=lambda _: {'a', 'b'}, lock=None, store=None)
    service = CoursePartsAnswerService(tmp_path, base)
    result = await service.within_documents(['a']).query('请引用《B.pdf》第1页的原文。')
    assert result['scope']['document_ids'] == ['a']
    assert result['citations'] == [] and result['usage_after']['requests'] == 0
    assert service.text.allowed(index) == {'a', 'b'}
