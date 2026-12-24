import httpx
import numpy as np

from research.local_reproduction_client_v2 import LocalModelSession
from research.real_vector_replay import RealVectorReplay


def test_real_response_rows_can_be_reordered_without_fabricating_a_request_or_usage(tmp_path):
    def response(request):
        a, b = np.zeros(1024), np.zeros(1024)
        a[0], b[1] = 1, 1
        return httpx.Response(200, json={'data': [{'index': 0, 'embedding': a.tolist()}, {'index': 1, 'embedding': b.tolist()}],
                                       'usage': {'prompt_tokens': 10, 'completion_tokens': 0}})
    source = LocalModelSession(tmp_path, transport=httpx.MockTransport(response))
    vectors = source.embed_sync(['[FIXTURE] inputA', '[FIXTURE] inputB'])

    def forbidden(request):
        raise AssertionError('Per-text replay must not create a new HTTP request')
    replay = RealVectorReplay(tmp_path, transport=httpx.MockTransport(forbidden))
    before = replay.stats()
    actual = replay.embed_sync(['[FIXTURE] inputB', '[FIXTURE] inputA'])
    assert np.array_equal(actual, vectors[[1, 0]])
    assert before == replay.stats() and len(replay.embedding_provenance) == 2
    assert {row['response_row'] for row in replay.embedding_provenance} == {0, 1}
