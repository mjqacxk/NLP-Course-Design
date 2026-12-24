import asyncio
import json
from types import SimpleNamespace

import pytest

from backend.embedding import ModelUnavailable
from research import live_pilot as pilot


def row(ident, category='definition', **kwargs):
    return {'id': ident, 'category': category, 'question': ident, 'reference_answer': 'fixture draft',
            'gold_evidence': [{'document_id': 'doc', 'page': 1}], 'recommendation_rank': None, **kwargs}


def test_selection_excludes_images_refusals_and_out_of_corpus_sources():
    candidates = [row('a'), row('b', 'comparison'), row('diagram', requires_image=True),
                  row('refusal', 'unanswerable'), row('outside', gold_evidence=[{'document_id': 'other', 'page': 9}])]
    source = [{'document_id': 'doc', 'page_start': 1, 'page_end': 1}]
    selected = pilot.select_questions({'items': candidates}, source, count=2)
    assert {q['id'] for q in selected} == {'a', 'b'}
    assert 'reference_answer' in selected[0]
    with pytest.raises(ValueError, match='Not enough'):
        pilot.select_questions({'items': candidates}, source, count=3)


@pytest.mark.asyncio
async def test_completed_components_resume_but_unknown_and_stop_never_resend(tmp_path):
    journal = pilot.Journal(tmp_path)
    calls = []

    async def action():
        calls.append(1)
        return {'fixture': 1}

    assert await journal.get('query', action) == {'fixture': 1}
    assert await pilot.Journal(tmp_path).get('query', action) == {'fixture': 1}
    assert len(calls) == 1
    pilot.write(tmp_path / 'tasks/uncertain.json', {'status': 'unknown'})
    with pytest.raises(ModelUnavailable, match='reconciliation'):
        await journal.get('uncertain', action)
    (tmp_path / 'STOP').write_text('stop', encoding='utf-8')
    with pytest.raises(ModelUnavailable, match='STOP'):
        await journal.get('never-started', action)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_failed_requests_are_retained_without_silent_retries(tmp_path):
    journal = pilot.Journal(tmp_path)
    calls = []

    async def failing():
        calls.append(1)
        raise RuntimeError('fixture request interrupted')

    with pytest.raises(RuntimeError):
        await journal.get('failure', failing)
    with pytest.raises(ModelUnavailable):
        await journal.get('failure', failing)
    assert len(calls) == 1
    assert pilot.read(tmp_path / 'tasks/failure.json')['status'] == 'error'


def test_draft_page_metrics_cannot_become_human_accuracy():
    question = row('q', gold_evidence=[{'document_id': 'doc', 'page': 1}, {'document_id': 'doc', 'page': 2}])
    score = pilot.draft_page_metrics(question, [{'document_id': 'doc', 'page_start': 1, 'page_end': 1}])
    assert score['draft_page_hit'] == 1 and score['draft_page_coverage'] == 0.5
    assert score['human_gold'] is False and score['answer_accuracy'] is None and score['faithfulness'] is None


def test_citation_markers_resolve_only_to_supplied_sources():
    sources = [{'document_id': 'doc', 'chunk_id': 'one', 'page_start': 2, 'page_end': 2}]
    valid = pilot.citation_audit({'answer': 'Fixture claim [SOURCE document=doc chunk=one]', 'citations': sources})
    assert valid['format_and_identity_valid'] and valid['cited_sources'][0]['page_start'] == 2
    assert not valid['semantic_support_reviewed']
    invalid = pilot.citation_audit({'answer': '[SOURCE document=doc chunk=invented]', 'citations': sources})
    assert not invalid['format_and_identity_valid'] and not invalid['cited_sources']
    assert not pilot.citation_audit({'answer': 'No source markers', 'citations': sources})['format_and_identity_valid']


def fixture_proposal(tmp_path, monkeypatch):
    snapshot = tmp_path / 'data/research_snapshots' / pilot.SNAPSHOT
    snapshot.mkdir(parents=True)
    (snapshot / 'manifest.json').write_text('{}', encoding='utf-8')
    pilot.write(snapshot / 'sources.json', [{'document_id': 'doc', 'page_start': 1, 'page_end': 1}])
    for name in pilot.CODE:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('# fixture code identity', encoding='utf-8')
    pilot.write(tmp_path / 'research/stage6/materials.json', {'items': [row(f'q{i}') for i in range(12)]})
    monkeypatch.setattr(pilot, 'load_snapshot', lambda _: {'index_id': 'fixture-index'})
    monkeypatch.setattr(pilot, 'Settings', lambda **_: SimpleNamespace(llm_missing=[], embedding_missing=[],
                        llm_model='fixture-model', llm_url='https://fixture.invalid', llm_revision='fixture-revision',
                        embedding_spec={'model': 'fixture-only'}))
    return pilot.proposal(tmp_path)


def test_plan_freezes_scope_and_execution_stops_before_clients_without_budget(tmp_path, monkeypatch):
    folder, plan = fixture_proposal(tmp_path, monkeypatch)
    assert plan['approved'] is False and plan['planned_answers'] == 72
    assert plan['spec']['course_gold'] is False
    assert pilot.validate_plan(tmp_path, folder) == plan
    with pytest.raises(ModelUnavailable, match='approval missing'):
        asyncio.run(pilot.execute(tmp_path, folder))
    assert not (folder / 'model_state').exists()
    path = tmp_path / pilot.CODE[0]
    path.write_text('changed', encoding='utf-8')
    with pytest.raises(ValueError, match='Code changed'):
        pilot.validate_plan(tmp_path, folder)


def test_tampered_plan_is_rejected_without_model_access(tmp_path, monkeypatch):
    folder, plan = fixture_proposal(tmp_path, monkeypatch)
    plan['spec']['caps']['usd'] = 100
    (folder / 'plan.json').write_text(json.dumps(plan), encoding='utf-8')
    with pytest.raises(ValueError, match='hash mismatch'):
        pilot.validate_plan(tmp_path, folder)


@pytest.mark.asyncio
async def test_recording_transport_decodes_gzip_once_and_redacts_credentials(tmp_path):
    import gzip
    import httpx
    from research.stage5_experiments import RecordingTransport

    class CompressedTransport(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            return httpx.Response(200, headers={'Content-Encoding': 'gzip'},
                                  stream=httpx.ByteStream(gzip.compress(b'{"message":"fixture-secret"}')),
                                  request=request)

    transport = RecordingTransport(tmp_path, secrets=['fixture-secret'], factory=CompressedTransport)
    async with httpx.AsyncClient(transport=transport) as client:
        response = await client.post('https://fixture.invalid', json={'prompt': 'fixture'})
    assert response.json() == {'message': 'fixture-secret'}
    assert response.headers.get('content-encoding') is None
    captured = pilot.read(next(tmp_path.glob('*.json')))
    assert captured['response_json'] == {'message': '[REDACTED]'} and 'error' not in captured
