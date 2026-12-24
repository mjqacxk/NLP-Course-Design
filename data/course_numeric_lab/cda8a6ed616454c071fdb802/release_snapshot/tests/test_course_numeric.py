import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.course_numeric import CourseNumericLab, public_numeric_research
from backend.main import create_app
from backend.course_percentages import correct as course_correct
from research.reproduction_io import write_json


def service(tmp_path, parsed, chunks=True):
    source = {'chunk_id': 'fixture-chunk', 'document_id': 'a' * 24, 'name': '[FIXTURE] course.pdf',
              'title': '[FIXTURE] probability', 'page_start': 4, 'page_end': 4,
              'text': '垃圾邮件估计概率85%，删除阈值95%。', 'url': '/api/documents/' + 'a' * 24 + '/file#page=4'}
    write_json(tmp_path / 'sources.json', [source])
    rag = SimpleNamespace(aquery_data=AsyncMock(return_value={'data': {'chunks': [source] if chunks else []}}))
    reader = SimpleNamespace(stats=lambda: {'requests': 0}, chat=lambda *_args, **_kwargs: json.dumps(parsed))
    lab = CourseNumericLab(tmp_path, enabled=True)
    lab.get = AsyncMock(return_value=(rag, tmp_path))
    lab.client = reader
    return lab, source


def test_calibration_and_unchanged_answer_use_the_same_retrieved_generation(tmp_path):
    lab, source = service(tmp_path, {'answer': '20 个百分点', 'calculation': '95% - 85% = 20%', 'citations': ['C1']})
    result = asyncio.run(lab.query('软模型与删除阈值相差多少个百分点？', mode='mix'))
    assert result['baseline_answer'] == '20 个百分点'
    assert result['answer'] == result['calibrated_answer'] == '10 个百分点'
    assert result['changed'] and result['citations'] == [source]
    assert all(row['page_start'] == 4 for row in result['numeric_sources'])
    assert all(row['text'] == source['text'] and row['page_end'] == 4 for row in result['numeric_sources'])
    saved = json.loads((tmp_path / 'queries' / (result['id'] + '.json')).read_text('utf8'))
    assert saved['raw_retrieval']['data']['chunks'] == [source]
    assert saved['parsed']['answer'] == '20 个百分点'
    assert lab.get.await_count == 1


def test_refusal_keeps_full_explanation_even_if_it_mentions_numbers(tmp_path):
    lab, _ = service(tmp_path, {'answer': '课程资料中证据不足，不能给出85%作为BERT准确率。', 'calculation': '', 'citations': []})
    result = asyncio.run(lab.query('BERT与GPT准确率相差多少个百分点？'))
    assert '证据不足' in result['answer'] and '不能给出' in result['answer']
    assert result['calibration']['state'] == 'insufficient_course_evidence'
    assert not result['changed'] and result['numeric_sources'] == []


def test_empty_retrieval_never_calls_numeric_reader(tmp_path):
    lab, _ = service(tmp_path, {}, chunks=False)

    def unused(*args, **kwargs):
        raise AssertionError('No evidence must not invoke the reader')

    lab.client.chat = unused
    result = asyncio.run(lab.query('两项百分比相差多少个百分点？'))
    assert '证据不足' in result['answer'] and result['citations'] == []


def test_model_cannot_invent_citation_id(tmp_path):
    lab, _ = service(tmp_path, {'answer': '10', 'calculation': '95-85', 'citations': ['C999']})
    with pytest.raises(ValueError, match='未提供'):
        asyncio.run(lab.query('两项百分比相差多少个百分点？'))


def test_calculation_cannot_borrow_an_operand_from_an_uncited_page(tmp_path):
    lab, source = service(tmp_path, {'answer': '20', 'calculation': '95% - 85%', 'citations': ['C1']})
    source['text'] = '[FIXTURE] probability85%.'
    uncited = {**source, 'chunk_id': 'second', 'page_start': 5, 'page_end': 5, 'text': '[FIXTURE] threshold95%.'}
    write_json(tmp_path / 'sources.json', [source, uncited])
    lab.get.return_value[0].aquery_data.return_value = {'data': {'chunks': [source, uncited]}}
    result = asyncio.run(lab.query('两项百分比相差多少个百分点？'))
    assert result['answer'] == '20' and result['calibration']['state'] == 'unbound_step'
    assert result['numeric_sources'] == []


@pytest.mark.parametrize('question,mode', [('解释Transformer', 'mix'), ('两项百分比相差多少？', 'unknown')])
def test_unsupported_requests_stop_before_loading_model(tmp_path, question, mode):
    lab = CourseNumericLab(tmp_path, enabled=True)
    lab.get = AsyncMock(side_effect=AssertionError('No model call for unsupported input'))
    with pytest.raises(ValueError):
        asyncio.run(lab.query(question, mode=mode))
    lab.get.assert_not_awaited()


def test_numeric_endpoint_is_separate_and_requires_local_profile(tmp_path):
    settings = Settings(root=tmp_path, data_dir=tmp_path / 'data')
    settings.course_demo_enabled = False
    with TestClient(create_app(settings)) as client:
        state = client.get('/api/course-numeric/status').json()
        assert not state['enabled'] and not state['indexed']
        assert state['public_research']['state'] == 'not_prepared'
        assert client.post('/api/course-numeric/query', json={'question': '百分比相差多少？'}).status_code == 409


def test_research_status_does_not_verify_missing_hashes(tmp_path):
    report = tmp_path / 'research/grounded_difference_safe'
    write_json(report / 'completion.json', {'evidence_sha256': {}})
    write_json(report / 'verification.json', {})
    assert public_numeric_research(tmp_path)['state'] == 'unverified'


def test_probability_notation_is_bound_to_literal_percentages():
    evidence = [{'id': 'C1', 'text': '[FIXTURE] P=0.85，即85%概率，删除阈值95%。'}]
    parsed = {'answer': '-0.10', 'calculation': '0.85 - 0.95'}
    result = course_correct('两者相差多少个百分点？', evidence, parsed)
    assert result['answer'] == '10' and result['operand_reporting_scales'] == [100, 100]
    assert {row['literal'] for group in result['bindings'] for row in group} == {'85', '95'}


@pytest.mark.parametrize('calculation', ['50% - 0% = 50%', '50% - 50% + 1%', '(50% - 50%) / 2'])
def test_adapter_does_not_infer_missing_operands_or_replace_compound_programs(calculation):
    evidence = [{'id': 'C1', 'text': '[FIXTURE] Real 50%, fake 50%.'}]
    result = course_correct('两者相差多少个百分点？', evidence, {'answer': '50', 'calculation': calculation})
    assert result['answer'] == '50'


def test_adapter_preserves_ambiguity_and_explicit_fractional_percent():
    evidence = [{'id': 'C1', 'text': '[FIXTURE] 0.85%, 85%, 95%.'}]
    ambiguous = course_correct('两者相差多少个百分点？', evidence, {'answer': '100', 'calculation': '0.85 - 0.95'})
    assert ambiguous['answer'] == '100'
    explicit = course_correct('两者相差多少个百分点？', evidence, {'answer': '100', 'calculation': '95% - 0.85%'})
    assert explicit['answer'] == '94.15'
