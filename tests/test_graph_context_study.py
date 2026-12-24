import json
from types import SimpleNamespace

import pytest
import tiktoken

from backend.embedding import ModelUnavailable
from research import graph_context_study as study
from research.graph_context_packing import METHODS, pack
from research.hotpot_qa_core import ModelSession, source_documents


def fixture():
    documents = source_documents([{'id': 'a', 'title': 'Alpha', 'text': '[FIXTURE] Alpha uses attention.'},
                                  {'id': 'b', 'title': 'Beta', 'text': '[FIXTURE] Beta is linked to Alpha.'}])
    graph = {'entities': [{'entity_name': 'Alpha', 'description': 'An entity description. ' * 40, 'source_id': 'c1'} for _ in range(5)],
             'relationships': [{'src_id': 'Beta', 'tgt_id': 'Alpha', 'description': 'A relation description. ' * 12, 'source_id': 'c2'},
                               {'src_id': 'Attention', 'tgt_id': 'Alpha', 'description': 'Attention relation.', 'source_id': 'c1'}]}
    return documents, graph, {'c1': documents[0], 'c2': documents[1]}


def test_graph_packing_keeps_relations_same_raw_evidence_and_token_limits():
    documents, graph, sources = fixture()
    passages = []
    encoder = tiktoken.get_encoding('cl100k_base')
    for method in METHODS:
        prompt, info = pack('Attention?', documents, ['a', 'b'], graph, sources, method, graph_tokens=400, relation_tokens=260)
        payload = json.loads(prompt)
        passages.append(payload['passages'])
        assert info['relationships'] > 0 and info['graph_tokens'] <= 400
        assert info['context_tokens'] <= 6000 and info['label_accessed'] is False
        for kind, cap in (('entities', info['entity_token_cap']), ('relationships', info['relation_token_cap'])):
            selected = [row for row in payload['graph'] if row['kind'] == kind]
            assert len(encoder.encode(json.dumps(selected, ensure_ascii=False))) <= cap
    assert passages[0] == passages[1] == passages[2]


def test_query_ranker_changes_relation_order_without_labels():
    documents, graph, sources = fixture()
    prompt, _ = pack('Attention', documents, ['a', 'b'], graph, sources, 'query_relations')
    assert json.loads(prompt)['graph'][0]['from'] == 'Attention'
    graph['relationships'][0]['source_id'] = 'missing'
    with pytest.raises(ValueError, match='tracked source'):
        pack('Attention', documents, ['a', 'b'], graph, sources, 'balanced')


@pytest.mark.parametrize('source_id', ['', 'c1<SEP>missing'])
def test_packer_rejects_untraceable_graph_records(source_id):
    documents, graph, sources = fixture()
    graph['entities'][0]['source_id'] = source_id
    with pytest.raises(ValueError, match='tracked source'):
        pack('Fixture', documents, ['a'], graph, sources, 'relation_first')


@pytest.mark.asyncio
async def test_run_requires_new_plan_bound_grant_before_client_creation(tmp_path, monkeypatch):
    monkeypatch.setattr(study, 'validate', lambda *_: ({'id': 'fixture'}, []))
    monkeypatch.setattr(study, 'configure', lambda *_: pytest.fail('Client configuration reached without grant'))
    with pytest.raises(ModelUnavailable, match='budget not approved'):
        await study.execute(tmp_path, tmp_path)


@pytest.mark.asyncio
async def test_llm_only_session_reloads_cached_response_without_embedding(tmp_path):
    calls = []

    async def llm(*args, **kwargs):
        calls.append(args)
        return '{"answer":"[FIXTURE]","citations":[]}'

    session = ModelSession(SimpleNamespace(llm=llm), tmp_path)
    assert await session.llm('fixture') == await session.llm('fixture')
    assert len(calls) == 1
    resumed = ModelSession(SimpleNamespace(llm=llm), tmp_path)
    await resumed.llm('fixture')
    assert len(calls) == 1


def recovery_fixture(folder, *, error='ConnectError', component='fixture', used=0):
    rule = {'max_extra_attempts': 8, 'max_rounds_per_component': 1, 'only_network_errors': True}
    study.write_json(folder / 'authorization.json', {'network_recovery': rule})
    study.write_json(folder / 'tasks' / (component + '.json'), {'status': 'error', 'id': component})
    for index in range(2):
        study.write_json(folder / 'requests' / (component + str(index) + '.json'),
                         {'operation_id': 'live-' + component, 'error': error, 'response_json': None})
    study.write_json(folder / 'network_recovery.json', [{'component': str(i), 'extra_attempts_reserved': 2} for i in range(used // 2)])
    return {'spec': {'config': {'network_recovery': rule}}}


def test_only_network_failure_gets_one_bounded_recovery_without_releasing_usage(tmp_path):
    plan = recovery_fixture(tmp_path)
    assert study.recover_network(tmp_path, plan, 'fixture') is True
    assert study.recover_network(tmp_path, plan, 'fixture') is False
    assert study.read(tmp_path / 'recovery/fixture.json')['status'] == 'error'
    assert study.read(tmp_path / 'network_recovery.json')[0]['unknown_usage_released'] is False


@pytest.mark.parametrize('error,used', [('LLMError', 0), ('ConnectError', 8)])
def test_format_failure_and_exhausted_recovery_are_not_retried(tmp_path, error, used):
    plan = recovery_fixture(tmp_path, error=error, used=used)
    assert study.recover_network(tmp_path, plan, 'fixture') is False
    assert (tmp_path / 'tasks/fixture.json').exists()
