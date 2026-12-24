import numpy as np
import pytest

from research.text_runners import DenseTextIndex, grounded_answer


class Embeddings:
    def __init__(self):
        self.texts, self.fail_call = [], None

    async def __call__(self, texts):
        self.texts.append(texts)
        if len(self.texts) == self.fail_call:
            raise RuntimeError('fixture embedding interruption')
        return np.asarray([[1., 0.] if 'alpha' in text.lower() else [0., 1.] for text in texts])


def index(tmp_path, embed, **kwargs):
    return DenseTextIndex(tmp_path, corpus_version='fixture-only', embedding_model='fixture-only', dimension=2, embed=embed, **kwargs)


@pytest.mark.asyncio
async def test_naive_has_no_extraction_and_persists_independently(tmp_path):
    embed = Embeddings()
    service = index(tmp_path, embed)
    await service.index_document('alpha-doc', 'alpha fixture source material.')
    await service.index_document('beta-doc', 'beta fixture source material.')
    built_calls = len(embed.texts)
    assert (await service.index_document('alpha-doc', 'alpha fixture source material.'))['reused']
    assert len(embed.texts) == built_calls
    loaded = index(tmp_path, embed)
    result = await loaded.retrieve('alpha question', 'naive')
    assert result['citations'][0]['document_id'] == 'alpha-doc'
    assert result['query_trace']['hypotheses'] == [] and not result['data']['entities']
    assert not (tmp_path / 'storage').exists()
    with pytest.raises(ValueError, match='text changed'):
        await loaded.index_document('alpha-doc', 'changed source')
    with pytest.raises(ValueError, match='configuration changed'):
        index(tmp_path, embed, chunk_tokens=101)


@pytest.mark.asyncio
async def test_hyde_averages_query_and_hypotheses_but_never_cites_hypotheses(tmp_path):
    embed = Embeddings()
    service = index(tmp_path, embed)
    await service.index_document('beta-doc', '[FIXTURE] beta source facts.')
    hypotheses = []

    async def hypothetical(prompt):
        hypotheses.append(prompt)
        return '[FIXTURE HYPOTHETICAL] beta hypothesis that must never become source evidence.'

    result = await service.retrieve('beta question', 'hyde', generate=hypothetical, hypotheses=2)
    assert len(hypotheses) == 2 and len(embed.texts[-1]) == 3
    assert embed.texts[-1][0] == 'beta question'
    assert result['citations'][0]['document_id'] == 'beta-doc'
    assert all('HYPOTHETICAL' not in row['text'] for row in result['citations'])
    seen = []

    async def answer(prompt, system_prompt):
        seen.append((prompt, system_prompt))
        return '[FIXTURE] answer'

    generated = await grounded_answer('beta question', result, answer)
    assert generated['llm_calls'] == 1 and generated['citations']
    assert 'HYPOTHETICAL' not in seen[0][0] and 'Real source passages:' in seen[0][0]
    with pytest.raises(ValueError, match='generator'):
        await service.retrieve('beta', 'hyde')


@pytest.mark.asyncio
async def test_incomplete_embedding_build_resumes_without_reembedding_finished_batches(tmp_path):
    embed = Embeddings()
    service = index(tmp_path, embed, chunk_tokens=4, overlap_tokens=0, batch_size=1)
    text = 'alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu'
    embed.fail_call = 2
    with pytest.raises(RuntimeError):
        await service.index_document('doc', text)
    with pytest.raises(ValueError, match='incomplete'):
        service.search([1., 0.])
    embed.fail_call = None
    await service.index_document('doc', text)
    assert embed.texts.count(embed.texts[0]) == 1
    assert service.search([1., 0.])


@pytest.mark.asyncio
async def test_dense_vectors_and_context_limits_fail_before_bad_results(tmp_path):
    embed = Embeddings()
    service = index(tmp_path, embed)
    for values in ([[0., 0.]], [[float('nan'), 1.]], [[1.]], []):
        with pytest.raises(ValueError):
            service.vectors(values, 1)
    await service.index_document('doc', 'alpha fixture source.')
    result = await service.retrieve('alpha')

    async def forbidden(*_args, **_kwargs):
        pytest.fail('No answer call without source context')

    assert (await grounded_answer('alpha', result, forbidden, context_tokens=1))['llm_calls'] == 0


def test_text_and_graph_adapters_share_chunk_texts(tmp_path):
    from research.paper_core import PublicCore

    embed = Embeddings()
    service = index(tmp_path / 'text', embed, chunk_tokens=7, overlap_tokens=2)
    core = PublicCore(tmp_path / 'graph', corpus_version='fixture-only', llm=lambda *_: None, embed=embed,
                      llm_model='fixture-only', embedding_model='fixture-only', dimension=2, chunk_tokens=7, overlap_tokens=2)
    source = ' [FIXTURE] alpha 中文测试\n\nbeta source with equal chunks and all unicode characters preserved.'
    assert [row['text'] for row in service.chunks('doc', source)] == [row['text'] for row in core.chunks('doc', source)]


@pytest.mark.asyncio
async def test_hyde_vector_matches_pinned_upstream_query_plus_hypothesis_average(tmp_path, monkeypatch):
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / 'research/sources/HyDE-reference/src/hyde/hyde.py'
    if not path.is_file():
        pytest.skip('Optional pinned HyDE source checkout not available')
    spec = importlib.util.spec_from_file_location('fixture_hyde_reference', path)
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    embed = Embeddings()
    service = index(tmp_path, embed)
    captured = []
    monkeypatch.setattr(service, 'search', lambda vector, k: captured.append(vector.copy()) or [])

    async def generate(_):
        return 'beta hypothesis'

    await service.retrieve('alpha question', 'hyde', generate=generate)

    class Encoder:
        def encode(self, text):
            return [1., 0.] if 'alpha' in text else [0., 1.]

    expected = reference.HyDE(None, None, Encoder(), None).encode('alpha question', ['beta hypothesis'])
    np.testing.assert_allclose(captured[0], expected[0])


def test_pinned_rq_control_flow_uses_three_routes_and_keeps_fixture_label():
    from pathlib import Path
    from research.rq_probe import probe, ROOT

    if not (Path(ROOT) / 'research/sources/RQ-RAG-df5f259').exists():
        pytest.skip('Optional pinned RQ-RAG source checkout not available')
    result = probe()
    assert result['fixture_only'] and not result['checkpoint_loaded']
    assert result['local_fixture_retrieval_calls'] == 3 and result['final_paths'] == 4
