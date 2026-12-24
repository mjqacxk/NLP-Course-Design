import asyncio
import json
from pathlib import Path

import numpy as np
import pytest

from backend.embedding import ModelUnavailable
from research.hotpot_qa_core import ModelSession, QuestionGraph, official_metrics, pack_prompt, parse_answer, source_documents
from research import hotpot_model_pilot as pilot
from research.paper_protocol import content_hash
from research.public_benchmark import sha256, write_json


def documents():
    return source_documents([{'id': 'HMM', 'title': 'HMM', 'text': '[FIXTURE] HMM is a sequence model.'},
                             {'id': 'CRF', 'title': 'CRF', 'text': '[FIXTURE] CRF is a sequence model.'}])


def test_qa_pack_reuses_graph_evidence_and_blocks_unprovided_sources():
    docs = documents()
    graph = {'entities': [{'entity_name': 'HMM', 'description': 'Fixture fact.', 'source_id': 'c1'}]}
    a, info = pack_prompt('Fixture?', docs, ['HMM'], graph, {'c1': docs[1]})
    b, _ = pack_prompt('Fixture?', docs, ['CRF'], graph, {'c1': docs[1]})
    assert json.loads(a)['graph'] == json.loads(b)['graph']
    assert info['visible_source_ids'] == ['S0', 'S1'] and info['context_tokens'] <= 6000
    assert parse_answer('{"answer":"HMM","citations":["S0"]}', info['visible_source_ids'])['answer'] == 'HMM'
    with pytest.raises(ValueError, match='not supplied'):
        parse_answer('{"answer":"HMM","citations":["invented"]}', info['visible_source_ids'])
    with pytest.raises(ValueError, match='unknown source'):
        pack_prompt('Fixture?', docs, ['HMM'], graph, {})


def test_parser_retains_insufficient_evidence_and_does_not_fix_invented_claims():
    value = parse_answer('```json\n{"answer":"insufficient evidence","citations":[]}\n```', [])
    assert value['answer'] == 'insufficient evidence'
    for text in ('not json', '{"answer":"","citations":[]}', '{"answer":"yes","citations":[3]}'):
        with pytest.raises((ValueError, TypeError)):
            parse_answer(text, [])


def test_summary_role_does_not_require_extraction_delimiters_but_actual_extraction_does():
    from backend.llm import DeepSeekClient, LLMError
    client = object.__new__(DeepSeekClient)
    client.strict = True
    summary = {'messages': [{'role': 'system', 'content': 'You are a Knowledge Graph Specialist. Synthesize descriptions into a cohesive summary.'}]}
    client.validate_content('A valid entity summary.', 'stop', summary)
    summary['messages'][0]['role'] = 'user'  # Actual official summary call is a user-only template.
    client.validate_content('A valid entity summary.', 'stop', summary)
    extraction = {'messages': [{'role': 'system', 'content': 'Knowledge Graph Specialist: entity<|#|> fields; finish with <|COMPLETE|>'}]}
    with pytest.raises(LLMError, match='完成标记'):
        client.validate_content('entity<|#|>HMM', 'stop', extraction)
    client.validate_content('entity<|#|>HMM\n<|COMPLETE|>', 'stop', extraction)
    with pytest.raises(LLMError, match='未正常完成'):
        client.validate_content('A truncated summary', 'length', summary)


@pytest.mark.asyncio
async def test_shared_provider_lock_and_caches_prevent_repeat_model_requests(tmp_path):
    class Provider:
        def __init__(self):
            self.active = self.peak = self.calls = 0

        async def invoke(self, result):
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.calls += 1
            await asyncio.sleep(.01)
            self.active -= 1
            return result

        async def llm(self, *_args, **_kwargs):
            return await self.invoke('[FIXTURE]')

        async def embed(self, _texts):
            return await self.invoke(np.asarray([[1., 2.]]))

    provider = Provider()
    session = ModelSession(provider, tmp_path)
    await asyncio.gather(session.llm('fixture'), session.embed(['fixture']))
    assert provider.peak == 1 and provider.calls == 2
    assert await session.llm('fixture') == '[FIXTURE]'
    assert (await session.embed(['fixture'])).shape == (1, 2)
    assert provider.calls == 2


@pytest.mark.asyncio
async def test_question_graph_runs_official_extraction_and_reload_without_cross_question_sources(tmp_path):
    from tests.test_official_lightrag import FixtureProvider
    fixture = FixtureProvider()

    class Provider:
        async def llm(self, prompt, system_prompt=None, history_messages=None, **kwargs):
            return await fixture.llm(prompt, system_prompt, **kwargs)

        async def embed(self, texts):
            return await fixture.embed(texts)

    session = ModelSession(Provider(), tmp_path / 'journal')
    docs = documents()
    service = QuestionGraph(tmp_path / 'graph', 'fixture-qa', docs, session, dimension=32)
    try:
        state = await service.build()
        assert state['entities'] == 2 and state['relations'] == 1 and state['chunks'] == 2
        result = await service.retrieve('Compare HMM and CRF sequence models')
        assert result['ranked_sources'] and set(result['ranked_sources']) <= {'HMM', 'CRF'}
        assert result['data']['entities'] and result['data']['relationships']
    finally:
        await service.close()
    reloaded = QuestionGraph(tmp_path / 'graph', 'fixture-qa', docs, session, dimension=32)
    assert (await reloaded.build())['input_sha256'] == state['input_sha256']


def test_official_answer_metrics_are_loaded_from_verified_upstream_functions():
    root = Path(__file__).resolve().parents[1]
    path = root / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py'
    if not path.exists():
        pytest.skip('Optional pinned official HotpotQA evaluator unavailable')
    funcs = official_metrics(path, 'd35fc91a6db21d791dbdda11daf3856e9359f5701d54e3eefba20d88fecc02c0')
    assert funcs['exact_match_score']('The Eiffel Tower.', 'Eiffel Tower')
    assert funcs['f1_score']('yes', 'yes indeed')[0] == 0
    assert funcs['f1_score']('Alpha Beta', 'Beta Gamma')[0] == .5


def fixture_plan(root):
    file = root / 'research/hotpot_model_pilot.py'
    file.parent.mkdir(parents=True)
    file.write_text('# fixture', encoding='utf-8')
    eval_path = root / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py'
    eval_path.parent.mkdir(parents=True)
    eval_path.write_text('# fixture evaluator', encoding='utf-8')
    config = {'methods': ['fixture'], 'caps': {'usd': 1.0}}
    spec = {'code_sha256': {'research/hotpot_model_pilot.py': sha256(file)}, 'config': config,
            'evaluator': {'sha256': sha256(eval_path)}}
    ident = content_hash(spec)[:24]
    folder = root / 'data/hotpot_model_pilots' / ident
    write_json(folder / 'protocol.json', {'id': ident, 'spec': spec})
    write_json(folder / 'questions.json', [])
    write_json(folder / 'references.json', {})
    binding = {'protocol_id': ident, 'caps': config['caps'], 'sources': [],
               'protocol_sha256': sha256(folder / 'protocol.json'), 'questions_sha256': sha256(folder / 'questions.json'),
               'references_sha256': sha256(folder / 'references.json')}
    plan = {'id': ident, 'binding': binding, 'plan_hash': content_hash(binding)[:24], 'config': config, 'methods': config['methods']}
    write_json(folder / 'plan.json', plan)
    return folder, plan


def test_model_execution_without_exact_budget_is_blocked_before_creating_clients(tmp_path):
    folder, _ = fixture_plan(tmp_path)
    with pytest.raises(ModelUnavailable, match='approval missing'):
        asyncio.run(pilot.execute(tmp_path, folder))
    assert not (folder / 'model_state').exists()


def test_changing_unhashed_duplicate_caps_is_rejected(tmp_path):
    folder, plan = fixture_plan(tmp_path)
    plan = json.loads((folder / 'plan.json').read_text('utf-8'))
    plan['config']['caps']['usd'] = 100
    write_json(folder / 'plan.json', plan)
    with pytest.raises(ValueError, match='scope|hash'):
        pilot.validate(tmp_path, folder)


def test_summary_publication_retries_only_bounded_file_lock_failures(tmp_path, monkeypatch):
    calls = []

    def intermittent(path, value):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError('fixture temporary reader lock')
        path.write_text(json.dumps(value), encoding='utf-8')

    monkeypatch.setattr(pilot, 'atomic_write_json', intermittent)
    monkeypatch.setattr(pilot.time, 'sleep', lambda _: None)
    path = tmp_path / 'summary.json'
    pilot.write_json(path, {'fixture': 1})
    assert len(calls) == 3 and json.loads(path.read_text('utf-8')) == {'fixture': 1}
    calls.clear()

    def locked(*_args):
        calls.append(1)
        raise PermissionError('fixture persistent lock')

    monkeypatch.setattr(pilot, 'atomic_write_json', locked)
    with pytest.raises(PermissionError):
        pilot.write_json(path, {'fixture': 2})
    assert len(calls) == 5


@pytest.mark.asyncio
async def test_terminal_graph_format_failure_keeps_text_controls_and_never_retries_extraction(tmp_path, monkeypatch):
    from types import SimpleNamespace
    methods = ['title_bm25', 'bge', 'hyde', 'lightrag_text', 'lightrag_full', 'lightrag_provenance', 'full_context_control']
    plan = {'id': 'fixture', 'plan_hash': 'fixture-hash', 'methods': methods}
    write_json(tmp_path / 'plan.json', plan)
    write_json(tmp_path / 'authorization.json', {'approved': True, 'plan_hash': 'fixture-hash', 'plan_sha256': sha256(tmp_path / 'plan.json')})
    write_json(tmp_path / 'questions.json', [{'id': 'q', 'type': 'comparison', 'question': '[FIXTURE] Compare HMM and CRF',
                                            'documents': [{'id': 'HMM', 'title': 'HMM', 'text': '[FIXTURE] HMM fact.'},
                                                          {'id': 'CRF', 'title': 'CRF', 'text': '[FIXTURE] CRF fact.'}]}])
    write_json(tmp_path / 'failed_graphs/q.json', {'plan_hash': 'fixture-hash', 'retry_permitted': False, 'reason': 'fixture_invalid_extraction'})
    monkeypatch.setattr(pilot, 'validate', lambda *_: ({}, plan))
    monkeypatch.setattr(pilot, 'configure', lambda *_: SimpleNamespace(llm_key='', embed_key=''))
    monkeypatch.setattr(pilot, 'DeepSeekClient', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(pilot, 'graph_embedding', lambda *_: SimpleNamespace(transport=None))
    monkeypatch.setattr(pilot, 'Provider', lambda *_args, **_kwargs: SimpleNamespace(require=lambda: None))
    monkeypatch.setattr(pilot, 'summarize', lambda *_: None)
    calls = []

    class Session:
        def __init__(self, *_):
            pass

        async def embed(self, texts):
            return np.ones((len(texts), 2))

        async def llm(self, prompt, *_):
            calls.append(prompt)
            return '{"answer":"[FIXTURE]","citations":[]}'

    class Graph:
        def __init__(self, *_):
            self.sources = {}

        async def build(self):
            pytest.fail('Terminal format failure must not repeat graph extraction')

        async def close(self):
            pass

    monkeypatch.setattr(pilot, 'ModelSession', Session)
    monkeypatch.setattr(pilot, 'QuestionGraph', Graph)
    await pilot.execute(tmp_path, tmp_path)
    results = [json.loads(path.read_text('utf-8')) for path in (tmp_path / 'results').glob('*.json')]
    assert len(results) == 7 and sum(bool(row.get('execution_error')) for row in results) == 3
    assert len(calls) == 5  # One hypothesis, four text-only method outputs.
    assert all(row['model_answer_requested'] is False for row in results if row.get('execution_error'))
