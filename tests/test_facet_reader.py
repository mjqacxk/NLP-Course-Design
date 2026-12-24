import json

import pytest

from backend.facet_reader import parse, request


def evidence():
    return [{'chunk_id': 'a', 'document_id': 'doc1', 'page_start': 1, 'page_end': 1, 'text': '词向量表示输入'},
            {'chunk_id': 'b', 'document_id': 'doc2', 'page_start': 2, 'page_end': 2, 'text': '奖励模型学习排序'}]


def test_part_cannot_borrow_other_parts_citation():
    raw = {'first': {'answer': '错误归属[C2]', 'citations': ['C1']},
           'second': {'answer': '排序[C2]', 'citations': ['C2']}}
    with pytest.raises(ValueError, match='未提供或未声明'):
        parse(json.dumps(raw), evidence())


def test_partial_refusal_keeps_supported_part():
    raw = {'first': {'answer': '词向量表示输入[C1]', 'citations': ['C1']},
           'second': {'answer': '凭记忆补充但没有引用', 'citations': []}}
    result = parse(json.dumps(raw), evidence())
    assert '凭记忆' not in result['answer']
    assert 'doc1' in result['answer'] and '证据不足' in result['answer']
    assert len(result['citations']) == 1


def test_request_has_no_reference_or_evaluation_fields():
    messages, schema = request('两个阶段有什么区别？', evidence())
    payload = json.loads(messages[-1]['content'])
    assert set(payload) == {'question', 'evidence'}
    assert schema['properties']['first'] is not schema['properties']['second']
