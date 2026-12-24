import httpx
import pytest

from research.rq_local_run import NativeSession, answer_confidence


def test_trained_backend_request_uses_explicit_token_ids_and_verified_resume(tmp_path):
    calls = []

    def respond(request):
        calls.append(request)
        assert request.url.host == '127.0.0.1' and request.url.port == 8776
        return httpx.Response(200, json={'tokens': [32007], 'stop_type': 'word', 'stopping_word': '[EOS]', 'truncated': False})

    session = NativeSession(tmp_path, max_requests=1, transport=httpx.MockTransport(respond))
    assert session.invoke([1, 32000]) == session.invoke([1, 32000])
    assert len(calls) == 1
    with pytest.raises(RuntimeError, match='cap reached'):
        session.invoke([1, 32001])
    receipt = next((tmp_path / 'requests').glob('*.json'))
    receipt.write_text(receipt.read_text('utf-8').replace('"tokens": [', '"tampered": ['), encoding='utf-8')
    with pytest.raises(ValueError, match='receipt hash'):
        session.invoke([1, 32000])


def test_rq_context_and_failed_attempt_are_not_silently_repaired(tmp_path):
    def fail(request):
        raise httpx.ConnectError('Model unavailable', request=request)

    session = NativeSession(tmp_path, transport=httpx.MockTransport(fail))
    with pytest.raises(ValueError, match='context exceeded'):
        session.invoke([1] * 4090)
    assert not list((tmp_path / 'requests').glob('*'))
    with pytest.raises(httpx.ConnectError):
        session.invoke([1, 32000])
    with pytest.raises(RuntimeError, match='unknown component retained'):
        session.invoke([1, 32000])


def test_hotpot_confidence_uses_all_answer_tokens_and_requires_raw_probabilities():
    import math
    rows = [{'top_logprobs': [{'logprob': math.log(p)}]} for p in (.3, .8, .4)]
    assert answer_confidence([13, 432, 528, 32007], rows) == pytest.approx(.6)
    assert answer_confidence([432, 528, 32007], rows[:1]) is None
