import json

import pytest

from backend.answer_release import ReleasedCourseAnswerService, citation_contract
from backend.course_answer import CourseAnswerService
from backend.answer_release import repair_citations, verified_quotes


def test_repair_recovers_literal_ocr_span_after_line_join():
    source = 'BART把随机单词设为文档开头，\n并旋转文档。'
    raw = json.dumps({'quotes': [{'source': 'C1', 'quote': source.replace('\n', '')},
                                {'source': 'C1', 'quote': 'BART采用999个预训练任务。'}]})
    assert verified_quotes(raw, [{'text': source}]) == [{'source': 'C1', 'quote': source}]


@pytest.mark.asyncio
@pytest.mark.parametrize('quote,accepted', [('BERT uses masked language modeling.', True),
                                           ('BERT has 999 trillion parameters.', False)])
async def test_literal_fallback_checks_actual_source(tmp_path, monkeypatch, quote, accepted):
    class Client:
        def __init__(self, *args, **kwargs):
            pass
        def chat(self, *args, **kwargs):
            return json.dumps({'quotes': [{'source': 'C1', 'quote': quote}]})
        def stats(self):
            return {'requests': 1}
    monkeypatch.setattr('backend.answer_release.LocalModelSession', Client)
    original = {'raw_answer': '{}', 'timings': {'total_s': 2}, 'evidence': [{
        'document_id': 'd', 'page_start': 1, 'page_end': 1,
        'text': 'BERT uses masked language modeling.'}]}
    result = await repair_citations(tmp_path, 'What does BERT use?', original)
    assert (result is not None) == accepted
    if accepted:
        assert result['citation_validation'] == 'literal_excerpt_checked'
        assert result['citations'][0]['document_id'] == 'd'
        assert result['timings']['total_s'] >= 2
        assert original['raw_answer'] == '{}'


def test_declared_reference_cannot_be_automatically_attached():
    assert not citation_contract(json.dumps({'answer': 'Unsupported assertion.', 'citations': ['C1']}))
    assert not citation_contract(json.dumps({'answer': 'Claim [C1]', 'citations': ['C1', 'C2']}))
    assert citation_contract(json.dumps({'answer': 'Claim [C1]', 'citations': ['C1']}))
    assert citation_contract(json.dumps({'answer': 'Insufficient evidence.', 'citations': []}))


@pytest.mark.asyncio
async def test_release_rejects_uncited_prose_without_changing_frozen_result(tmp_path, monkeypatch):
    original = {'raw_answer': json.dumps({'answer': 'unsupported', 'citations': ['C1']}),
                'answer': 'unsupported [SOURCE document=d pages=1-1]', 'citations': [{'document_id': 'd'}]}
    async def query(self, question, **kwargs):
        return original
    monkeypatch.setattr(CourseAnswerService, 'query', query)
    async def failed_repair(*args):
        return None
    monkeypatch.setattr('backend.answer_release.repair_citations', failed_repair)
    result = await ReleasedCourseAnswerService(tmp_path, None).query('question')
    assert result['citation_validation'] == 'rejected' and result['citations'] == []
    assert original['citations'] and original['answer'].startswith('unsupported')
