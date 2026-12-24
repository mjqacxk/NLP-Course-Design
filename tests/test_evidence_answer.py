import asyncio
import json

import pytest

from backend.evidence_answer import (apply_verdicts, claim_candidates, read_answer, render_claims)


def source():
    return {'document_id': 'abc', 'page_start': 18, 'page_end': 18,
            'text': '[SOURCE document=abc pages=18-18]\nSelf-attention + 全连接网络 = Transformer'}


def claim(quote='Self-attention + 全连接网络', key='C1'):
    return {'statement': 'Transformer 包括自注意力和全连接网络。', 'evidence': [{'id': key, 'quote': quote}]}


def test_literal_quotes_allow_linebreak_normalization_and_bind_original_page():
    claims, rejected = claim_candidates({'claims': [claim('Self-attention\n+ 全连接网络')]}, [source()])
    assert len(claims) == 1 and not rejected
    answer, citations = render_claims(claims, [source()])
    assert '[SOURCE document=abc pages=18-18]' in answer
    assert citations == [source()]


@pytest.mark.parametrize('value', [claim('Transformer 训练速度更快'), claim(key='C9'), claim('Self'),
                                  claim('[SOURCE document=abc pages=18-18]')])
def test_fabricated_trivial_and_source_marker_quotes_are_rejected(value):
    claims, rejected = claim_candidates({'claims': [value]}, [source()])
    assert not claims and rejected


def test_duplicate_and_partial_verification_cannot_silently_pass():
    claims, rejected = claim_candidates({'claims': [claim(), claim()]}, [source()])
    assert len(claims) == len(rejected) == 1
    with pytest.raises(ValueError, match='完整覆盖'):
        apply_verdicts(claims, {'verdicts': []})
    with pytest.raises(ValueError):
        apply_verdicts(claims, {'verdicts': [{'claim_id':'A1','verdict':'supported'}] * 2})


def test_unsupported_efficiency_is_removed_without_replacing_original_fact():
    candidates = [dict(claim(), claim_id='A1'), dict(claim(), statement='训练速度提高两倍。', claim_id='A2')]
    accepted, rejected = apply_verdicts(candidates, {'verdicts': [
        {'claim_id':'A1','verdict':'supported','reason':'原文列出组成'},
        {'claim_id':'A2','verdict':'unsupported','reason':'原文无速度实验'}]})
    answer, cites = render_claims(accepted, [source()])
    assert '提高两倍' not in answer and len(rejected) == 1 and cites


def test_empty_evidence_does_not_call_models():
    class Unused:
        def chat(self, *args, **kwargs):
            raise AssertionError('No model call expected')
    result = asyncio.run(read_answer(Unused(), '问题', []))
    assert '证据不足' in result['answer'] and not result['citations']


def test_reader_keeps_draft_and_checker_rejections_for_audit():
    class Client:
        def __init__(self):
            self.results = [json.dumps({'claims':[claim()], 'insufficient':False}),
                            json.dumps({'verdicts':[{'claim_id':'A1','verdict':'uncertain','reason':'待核对'}]})]
        def chat(self, *args, **kwargs):
            return self.results.pop(0)
    stages = []
    async def phase(key, message):
        stages.append(key)
    result = asyncio.run(read_answer(Client(), '组成？', [source()], on_stage=phase))
    assert stages == ['generation','verification']
    assert 'Transformer' in result['candidate_answer'] and '证据不足' in result['answer']
    assert result['raw_reader'] and result['raw_verifier'] and result['rejected']
