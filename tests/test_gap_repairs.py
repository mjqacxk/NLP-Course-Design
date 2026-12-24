"""Behavioral regressions for the 2026-11-09 audit, without live model calls."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pymupdf
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from backend.answer_release import ReleasedCourseAnswerService, literal_contract
from backend.atomic_io import write_json
from backend.chat_runs import ChatRuns
from backend.course_answer import CourseAnswerService
from backend.course_parts import CoursePartsAnswerService, merge_parts, requested_page
from backend.parsing import digest
from backend.reviewed_course import ReviewedCourseDemo
from backend.runtime_client import RuntimeModelSession
from backend.serving_manifest import required_files, seal
from backend.store import Store, now


def source(store, folder, name='lesson.pdf', text='BERT uses masked language modeling.'):
    path = folder / name
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((40, 50), text)
        pdf.save(path)
    doc = store.register(path)
    store.execute("UPDATE documents SET status='parsed',page_count=1 WHERE id=?", (doc['id'],))
    return {'document_id': doc['id'], 'page_start': 1, 'page_end': 1, 'text': text,
            'document_sha256': doc['sha256'], 'chunk_id': doc['id'] + '-p1',
            'name': name, 'title': name, 'url': f'/api/documents/{doc["id"]}/file#page=1'}


def result(row=None, **changes):
    value = {'answer': 'answer', 'citations': [row] if row else [], 'evidence': [row] if row else [],
        'raw_answer': None, 'index_id': 'index', 'scope': {'id': 'index'}, 'mode': 'course_text',
        'method': 'fixture', 'policy': 'fixture', 'model': 'fixture', 'answer_cache_hit': True,
        'usage_before': {'requests': 0}, 'usage_after': {'requests': 0}, 'timings': {'total_s': .1},
        'context': {'context_tokens': 100, 'budget': 2800}}
    return {**value, **changes}


def test_cited_invented_fact_fails_literal_policy():
    evidence = [{'text': 'BERT uses masked language modeling.'}]
    assert not literal_contract(json.dumps({'answer': 'BERT has 999 trillion parameters.[C1]', 'citations': ['C1']}), evidence)
    assert literal_contract(json.dumps({'answer': evidence[0]['text'] + '[C1]', 'citations': ['C1']}), evidence)
    assert not literal_contract(json.dumps({'answer': evidence[0]['text'] + '[C1] More unsupported facts.', 'citations': ['C1']}), evidence)


@pytest.mark.asyncio
async def test_repair_removes_invented_fact_and_accounts_for_fresh_call(tmp_path, monkeypatch):
    row = {'document_id': 'd', 'page_start': 1, 'page_end': 1, 'text': 'BERT uses masked language modeling.'}
    raw = json.dumps({'answer': 'BERT has 999 trillion parameters.[C1]', 'citations': ['C1']})
    original = result(row, raw_answer=raw)
    monkeypatch.setattr(CourseAnswerService, 'query', AsyncMock(return_value=original))
    class Client:
        def __init__(self, *args, **kwargs):
            self.requests = 0
        def chat(self, *args, **kwargs):
            self.requests += 1
            return json.dumps({'quotes': [{'source': 'C1', 'quote': row['text']}]})
        def stats(self):
            return {'requests': self.requests}
    monkeypatch.setattr('backend.answer_release.LocalModelSession', Client)
    value = await ReleasedCourseAnswerService(tmp_path, None).query('What does BERT use?')
    assert '999' not in value['answer'] and row['text'] in value['answer']
    assert value['answer_cache_hit'] is False and value['usage_total']['requests'] == 1
    assert original['raw_answer'] == raw


@pytest.mark.asyncio
async def test_repair_cannot_switch_to_archived_source(tmp_path, monkeypatch):
    store = Store(tmp_path / 'data')
    first = source(store, tmp_path)
    second = source(store, tmp_path, 'other.pdf', 'An archived source contains a long original quote.')
    store.execute('UPDATE documents SET removed=1 WHERE id=?', (second['document_id'],))
    original = result(first, evidence=[first, second], raw_answer=json.dumps({'answer': 'Uncited', 'citations': ['C1']}))
    monkeypatch.setattr(CourseAnswerService, 'query', AsyncMock(return_value=original))
    monkeypatch.setattr('backend.answer_release.repair_citations', AsyncMock(return_value={**original, 'citations': [second]}))
    text = SimpleNamespace(index=lambda: SimpleNamespace(), store=store)
    with pytest.raises(ValueError, match='归档或变更'):
        await ReleasedCourseAnswerService(tmp_path, text).query('question')


@pytest.mark.asyncio
async def test_archived_graph_sources_are_not_retrieved(tmp_path):
    store = Store(tmp_path / 'data')
    row = source(store, tmp_path)
    target = tmp_path / 'index'
    write_json(target / 'sources.json', [row])
    store.execute('UPDATE documents SET removed=1 WHERE id=?', (row['document_id'],))
    service = ReviewedCourseDemo(tmp_path, True, store)
    service.get = AsyncMock(return_value=(None, target))
    service.serving_folder = lambda: (target, {})
    service.client = SimpleNamespace(stats=lambda: {'requests': 0})
    service.lexical = lambda *_: [row['chunk_id']]
    value = await service.query('BERT', method='bm25', search_only=True)
    assert value['citations'] == value['evidence'] == [] and value['scope']['pages'] == 0


def test_serving_manifest_rejects_changed_sources_and_vectors(tmp_path, monkeypatch):
    target = tmp_path / 'data/course_design/reviewed/index'
    state = {'id': 'release', 'ocr_pages': []}
    for name in required_files():
        write_json(target / name, {'release_id': 'release'} if name == 'ready.json' else {})
    pointer = seal(tmp_path, target, state)
    monkeypatch.setattr('backend.reviewed_course.release', lambda root: state)
    service = ReviewedCourseDemo(tmp_path, True)
    assert service.serving_folder()[0] == target
    for name in ('sources.json', 'graph/course_demo/vdb_entities.json'):
        path = target / name
        original = path.read_bytes()
        path.write_text('changed', encoding='utf-8')
        with pytest.raises(ValueError, match='文件已变化'):
            service.serving_folder()
        with pytest.raises(ValueError, match='文件已变化'):
            seal(tmp_path, target, state)
        path.write_bytes(original)
    assert service.serving_folder()[0] == target and pointer['manifest_sha256']


def test_reviewed_graph_readiness_does_not_depend_on_legacy_index(tmp_path, monkeypatch):
    from backend.course_demo import CourseDemo
    monkeypatch.setattr(CourseDemo, 'status', lambda self: pytest.fail('Legacy readiness must not be consulted'))
    service = ReviewedCourseDemo(tmp_path, True)
    service.serving_folder = lambda: (tmp_path, {'id': 'serving'})
    service.services_online, service.health_checked = True, time.monotonic()
    assert service.status()['ready'] is True


@pytest.mark.parametrize('question', [
    '《lesson.pdf》PDF 物理第 1 页，请解释 BERT，仅使用这一页。',
    '《lesson.pdf》PDF 物理第 1 页，请解释 BERT，仅使用这一页？',
    '请只根据《lesson.pdf》第 1 页回答 BERT 是什么？',
    '请根据《lesson》第1页回答。',
])
def test_page_constraint_does_not_depend_on_final_punctuation(question):
    index = SimpleNamespace(sources=[{'name': 'lesson.pdf', 'document_id': 'd', 'page_start': 1, 'page_end': 1}],
                            visible_scope=lambda allowed: {'id': 'index'})
    text = SimpleNamespace(index=lambda: index, allowed=lambda _: {'d'})
    assert requested_page(text, question)[1] == {('d', 1, 1)}


@pytest.mark.asyncio
async def test_page_constraint_limits_anchor_pool_and_each_split_question(tmp_path, monkeypatch):
    store = Store(tmp_path / 'data')
    row = source(store, tmp_path)
    other = {**row, 'page_start': 2, 'page_end': 2, 'chunk_id': 'other', 'text': 'outside page'}
    index = SimpleNamespace(id='index', sources=[row, other], visible_scope=lambda _: {'id': 'index'})
    text = SimpleNamespace(index=lambda: index, allowed=lambda _: {row['document_id']}, lock=asyncio.Lock(), store=store)
    observed = []
    async def query(self, question, **kwargs):
        if hasattr(self.text, 'permitted'):
            _, pool = await self.text.search(question)
            assert self.text.index().sources == pool == [row]
            observed.append('scoped')
            return result(row)
        observed.append('all')
        return result(other)
    monkeypatch.setattr(ReleasedCourseAnswerService, 'query', query)
    value = await CoursePartsAnswerService(tmp_path, text).query(
        '（1）请只根据《lesson.pdf》第1页回答 BERT 是什么？\n（2）什么是注意力？')
    assert observed == ['scoped', 'all'] and value['part_results'][0]['citations'] == [row]
    value = await CoursePartsAnswerService(tmp_path, text).query(
        '（1）请只根据《lesson.pdf》第9页回答 BERT 是什么？\n（2）什么是注意力？')
    assert value['part_results'][0]['citations'] == []


@pytest.mark.asyncio
async def test_concurrent_history_uses_preceding_completed_turn_and_keeps_validation(tmp_path):
    store = Store(tmp_path)
    store.execute('INSERT INTO conversations VALUES (?,?,?)', ('c', 'old', now()))
    for role, content in [('user', 'old question'), ('assistant', 'old answer')]:
        store.execute('INSERT INTO messages(conversation_id,role,content,metadata,created_at) VALUES (?,?,?,?,?)', ('c', role, content, '{}', now()))
    histories = {}
    async def query(question, **kwargs):
        histories[question] = kwargs['history']
        await asyncio.sleep(.01)
        return result(answer='answer ' + question, citation_validation='literal_excerpt_checked', citation_repair_usage={'requests': 1})
    tasks = set()
    runs = ChatRuns(store, SimpleNamespace(query=query, status=lambda: {'available': True}), tasks)
    runs.start('a' * 32, 'A', 'c')
    runs.start('b' * 32, 'B', 'c')
    await asyncio.gather(*list(tasks))
    assert [r['content'] for r in histories['A']] == ['old question', 'old answer']
    assert [r['content'] for r in histories['B']] == ['A', 'answer A']
    metadata = runs.get('a' * 32)['result']['metadata']
    assert metadata['citation_validation'] == 'literal_excerpt_checked' and metadata['citation_repair_usage']['requests'] == 1


def test_owner_pid_without_a_task_is_recovered(tmp_path):
    store = Store(tmp_path)
    first = ChatRuns(store, None, set())
    first.reserve('c' * 32, 'abandoned', 'c')
    second = ChatRuns(store, None, set())
    assert second.get('c' * 32)['state'] == 'interrupted'


def test_failed_runtime_request_can_retry_without_erasing_the_failed_attempt(tmp_path):
    calls = []
    def respond(request):
        calls.append(request)
        return httpx.Response(503, text='temporarily unavailable') if len(calls) == 1 else httpx.Response(200,
            json={'choices': [{'finish_reason': 'stop', 'message': {'content': 'ok'}}],
                  'usage': {'prompt_tokens': 5, 'completion_tokens': 1}})
    client = RuntimeModelSession(tmp_path, transport=httpx.MockTransport(respond))
    messages = [{'role': 'user', 'content': 'same question'}]
    with pytest.raises(httpx.HTTPStatusError):
        client.chat(messages, max_tokens=10)
    assert client.chat(messages, max_tokens=10) == client.chat(messages, max_tokens=10) == 'ok'
    assert len(calls) == 2 and client.stats()['states'] == {'failed': 1, 'success': 1}
    assert len(list((tmp_path / 'requests').glob('*.json'))) == 2


def test_atomic_json_and_shared_client_initialization_do_not_race(tmp_path):
    path = tmp_path / 'value.json'
    def publish(i):
        write_json(path, {'writer': i})
        return RuntimeModelSession(tmp_path / 'inference').stats()['requests']
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert list(pool.map(publish, range(24))) == [0] * 24
    assert json.loads(path.read_text('utf-8'))['writer'] in range(24)
    assert not list(tmp_path.rglob('*.tmp'))


def test_merged_diagnostics_aggregate_both_parts():
    first = result(context={'context_tokens': 100, 'budget': 2800}, timings={'total_s': .1, 'retrieval_s': .02})
    second = result(context={'context_tokens': 200, 'budget': 2800}, timings={'total_s': .2, 'retrieval_s': .03})
    value = merge_parts([first, second])
    assert value['context']['context_tokens'] == 300 and value['context']['budget'] == 5600
    assert value['timings']['retrieval_s'] == .05 and len(value['part_diagnostics']) == 2


@pytest.mark.parametrize('study', ['course_bridge_validation', 'paper_equal_supplement'])
def test_forged_core_score_is_rejected_by_recomputation(study):
    from research.verify_course_followup import folder, verify_bridge, verify_paper
    target, data = folder(study)
    if study == 'course_bridge_validation':
        data['summary']['both']['raw_correct'] = 999
        check = verify_bridge
    else:
        data['summary']['graph_supplement']['grounded_answer'] = 999
        check = verify_paper
    with pytest.raises(AssertionError):
        check(target, data)


def test_rule_replay_requires_its_own_bound_checksum(tmp_path):
    from backend.followup_status import followup_snapshot
    folder = tmp_path / 'research/course_bridge_validation/version'
    write_json(folder / 'results.json', {'summary': {'both': {}}, 'complete': True})
    parent_sha = digest(folder / 'results.json')
    write_json(folder.parent / 'active.json', {'folder': folder.relative_to(tmp_path).as_posix(), 'results_sha256': parent_sha})
    replay = folder / 'rule-replay.json'
    write_json(replay, {'model_results_sha256': parent_sha, 'summary': {'both': {'correct': 6}}})
    assert 'rules' not in followup_snapshot(tmp_path)['course_bridge_validation']
    proof = tmp_path / 'research/followup_checks/test/verification.json'
    write_json(proof, {'passed': True, 'at': 'fixture', 'result_hashes': {'course_bridge_validation': parent_sha},
                      'rule_replay_sha256': digest(replay)})
    write_json(tmp_path / 'research/followup-release.json', {'path': proof.relative_to(tmp_path).as_posix(), 'sha256': digest(proof)})
    assert followup_snapshot(tmp_path)['course_bridge_validation']['rules']['both']['correct'] == 6
    write_json(replay, {'model_results_sha256': parent_sha, 'summary': {'both': {'correct': 999}}})
    with pytest.raises(HTTPException) as error:
        followup_snapshot(tmp_path)
    assert error.value.status_code == 409


def test_reupload_restores_a_lost_canonical_file(tmp_path):
    from backend.main import create_app
    from backend.config import Settings
    settings = Settings(root=tmp_path, data_dir=tmp_path / 'data')
    app = create_app(settings)
    row = source(app.state.store, tmp_path)
    doc = app.state.store.document(row['document_id'])
    content = Path(doc['path']).read_bytes()
    Path(doc['path']).unlink()
    with TestClient(app) as client:
        response = client.post('/api/documents/upload', files={'file': ('recovered.pdf', content, 'application/pdf')})
        assert response.status_code == 202 and response.json()['source_recovered']
        assert client.get(f'/api/documents/{row["document_id"]}/file').content == content


def test_unrelated_rule_archive_does_not_disable_huffman(tmp_path, monkeypatch):
    from backend.course_rule_lab import RULES, rules_router
    store = Store(tmp_path / 'data')
    base = source(store, tmp_path)
    rows = []
    for i, (name, (lecture, page, begin, end)) in enumerate(RULES.items()):
        rows.append({**base, 'name': lecture + 'fixture.pdf', 'page_start': page, 'text': begin + '\nfixture\n' + end,
                     **({'document_id': 'missing-bigram'} if name == 'bigram' else {})})
    write_json(tmp_path / 'data/course_text/active.json', {'id': 'a' * 24})
    monkeypatch.setattr('backend.course_rule_lab.CourseTextIndex', lambda _: SimpleNamespace(sources=rows))
    app = FastAPI()
    app.include_router(rules_router(tmp_path, store))
    with TestClient(app) as client:
        availability = client.get('/api/course-rules').json()['availability']
        assert availability['bpe_huffman']['available'] and not availability['bpe_bigram']['available']
        response = client.post('/api/course-rules/compute', json={'kind': 'bpe_huffman', 'pairs': {'ab': 3, 'bc': 8}, 'weights': [7, 10]})
        assert response.status_code == 200 and response.json()['final'] == '15'


@pytest.mark.asyncio
async def test_checked_reader_cannot_publish_a_model_approved_invented_fact(tmp_path, monkeypatch):
    from backend.checked_release import ReleasedCheckedAnswerService
    from backend.evidence_answer_v2 import SourceBoundAnswerService
    store = Store(tmp_path / 'data')
    row = source(store, tmp_path)
    candidate = result(row, answer='BERT has 999 trillion parameters.', raw_reader='candidate',
        verification={'retained_claims': 1, 'removed_claims': 0, 'automatic': True},
        quality_usage_before={'requests': 0}, quality_usage_after={'requests': 2})
    monkeypatch.setattr(SourceBoundAnswerService, 'query', AsyncMock(return_value=candidate))
    class Client:
        def __init__(self, *args, **kwargs):
            self.calls = 0
        def stats(self):
            return {'requests': self.calls}
        def chat(self, *args, **kwargs):
            self.calls += 1
            return json.dumps({'quotes': [{'source': 'C1', 'quote': row['text']}]})
    monkeypatch.setattr('backend.answer_release.LocalModelSession', Client)
    course = SimpleNamespace(root=tmp_path, store=store, serving_folder=lambda: (tmp_path / 'index', {}))
    value = await ReleasedCheckedAnswerService(course).query('What does BERT use?')
    assert '999' not in value['answer'] and row['text'] in value['answer']
    assert 'verification' not in value and value['candidate_verification']['retained_claims'] == 1


def test_combined_catalog_manifest_and_version_describe_all_questions(tmp_path):
    from backend.round_status import rounds_router
    old, expansion, version = 'a' * 24, 'b' * 24, 'c' * 24
    root = tmp_path / 'research'
    write_json(root / 'course_rounds/pointer.json', {'id': old})
    write_json(root / 'course_benchmark_expansion/pointer.json', {'id': expansion})
    target = root / 'course_benchmark_expansion' / expansion / 'extension' / version
    write_json(target / 'expanded-course-silver.json', [{'id': 'old', 'type': 'definition'}])
    write_json(target / 'manifest.json', {'id': version, 'n': 1, 'holdout': 0, 'all_types': {'definition': 1},
        'files_sha256': {'expanded-course-silver.json': digest(target / 'expanded-course-silver.json')}})
    write_json(target.parent.parent / 'extension-pointer.json', {'id': version, 'manifest_sha256': digest(target / 'manifest.json')})
    cohort = root / 'course_confirmation_v2' / ('d' * 24)
    write_json(cohort.parent / 'active.json', {'folder': cohort.relative_to(tmp_path).as_posix()})
    app = FastAPI()
    app.include_router(rounds_router(tmp_path))
    versions = []
    with TestClient(app) as client:
        for question in ('first added question', 'changed added question'):
            write_json(cohort / 'cohort.json', {'practice': [{'id': 'extra', 'question': question,
                'answer': 'answer', 'source': {'document_id': 'doc'}}]})
            write_json(cohort / 'cohort-manifest.json', {'sha256': digest(cohort / 'cohort.json'), 'counts': {'practice': 1}})
            response = client.get('/api/course-rounds/dataset/latest')
            assert response.status_code == 200
            data = response.json()
            assert data['manifest']['n'] == len(data['questions']) == 2
            assert data['manifest']['id'] != version and data['manifest']['base_manifest']['n'] == 1
            assert client.get('/api/course-rounds/status').json()['latest_catalog']['id'] == data['manifest']['id']
            versions.append(data['manifest']['id'])
    assert versions[0] != versions[1]


@pytest.mark.asyncio
async def test_numeric_pilot_uses_retryable_runtime_without_changing_frozen_reader(tmp_path, monkeypatch):
    from backend.runtime_numeric import RuntimeNumericLab
    write_json(tmp_path / 'ready.json', {})
    monkeypatch.setattr('backend.runtime_numeric.lab_folder', lambda root: tmp_path)
    rag = SimpleNamespace(initialize_storages=AsyncMock())
    monkeypatch.setattr('backend.runtime_numeric.make_rag', lambda *args: rag)
    lab = RuntimeNumericLab(tmp_path, enabled=True)
    assert (await lab.get())[0] is rag
    assert isinstance(lab.client, RuntimeModelSession)
    assert lab.client.folder == tmp_path / 'query_runtime_v2'


@pytest.mark.asyncio
async def test_numeric_pilot_revalidates_sources_after_computation(tmp_path, monkeypatch):
    from backend.runtime_numeric import RuntimeNumericLab
    from backend.course_numeric import CourseNumericLab
    store = Store(tmp_path / 'data')
    row = source(store, tmp_path)
    write_json(tmp_path / 'sources.json', [row])
    monkeypatch.setattr('backend.runtime_numeric.lab_folder', lambda root: tmp_path)
    monkeypatch.setattr('backend.runtime_numeric.release', lambda root: {'ocr_pages': [
        {'document_id': row['document_id'], 'source_sha256': row['document_sha256']} ]})
    async def compute(self, *args):
        store.execute('UPDATE documents SET removed=1 WHERE id=?', (row['document_id'],))
        return {'citations': [row], 'numeric_sources': [row]}
    monkeypatch.setattr(CourseNumericLab, 'query', compute)
    with pytest.raises(ValueError, match='归档或变更'):
        await RuntimeNumericLab(tmp_path, True, store=store).query('95%与85%相差多少个百分点？')


def test_archived_source_is_hidden_from_live_graph_browser(tmp_path, monkeypatch):
    from backend.release_review import reviewed_graph, graph_item, digest as content_digest
    store = Store(tmp_path / 'data')
    row = source(store, tmp_path)
    node = {'id': 'BERT', 'properties': {'description': 'definition'}, 'sources': [row]}
    state = {'id': 'release', 'ocr_pages': [{'document_id': row['document_id'], 'source_sha256': row['document_sha256']}],
        'graph_decisions': {content_digest(graph_item('entity', node)): {'disposition': 'published',
            'properties_sha256': content_digest(node['properties']), 'display_description': 'definition',
            'review_status': 'autonomous', 'reason': 'fixture'}}}
    monkeypatch.setattr('backend.release_review.release', lambda root: state)
    graph = {'nodes': [node], 'edges': []}
    assert len(reviewed_graph(tmp_path, graph, store)['nodes']) == 1
    store.execute('UPDATE documents SET removed=1 WHERE id=?', (row['document_id'],))
    assert reviewed_graph(tmp_path, graph, store)['nodes'] == []
    assert graph['nodes'] == [node]


def test_source_cannot_override_the_published_document_version(tmp_path):
    from backend.source_state import valid_sources
    store = Store(tmp_path / 'data')
    row = source(store, tmp_path)
    assert valid_sources(store, [row], expected={row['document_id']: 'different-version'}) == []
    assert valid_sources(store, [row], expected={}) == []


@pytest.mark.asyncio
@pytest.mark.parametrize('question', ['请只根据课件的第二十七页解释 BPE？', '请仅使用 lec4.pdf 第27页解释 BPE？'])
async def test_unrecognized_page_constraint_never_falls_back_to_global_search(tmp_path, question):
    index = SimpleNamespace(visible_scope=lambda allowed: {'id': 'index'}, sources=[])
    text = SimpleNamespace(index=lambda: index, allowed=lambda index: set())
    value = await CoursePartsAnswerService(tmp_path, text).query(question)
    assert value['scope']['pages'] == 0 and value['usage_total']['requests'] == 0
    assert not value['citations'] and '未能识别指定页范围' in value['answer']


@pytest.mark.asyncio
async def test_graph_reader_applies_page_scope_before_packing(tmp_path):
    store = Store(tmp_path / 'data')
    first = source(store, tmp_path)
    second = source(store, tmp_path, 'other.pdf', 'Another document contains different evidence.')
    target = tmp_path / 'index'
    write_json(target / 'sources.json', [first, second])
    service = ReviewedCourseDemo(tmp_path, True, store)
    service.manifest = {'documents': {r['document_id']: r['document_sha256'] for r in (first, second)}}
    service.get = AsyncMock(return_value=(None, target))
    service.serving_folder = lambda: (target, {})
    service.client = SimpleNamespace(stats=lambda: {'requests': 0})
    service.lexical = lambda *_: [first['chunk_id'], second['chunk_id']]
    value = await service.query('请只根据《other.pdf》第1页检索证据？', method='bm25', search_only=True)
    assert [r['document_id'] for r in value['citations']] == [second['document_id']]
    assert value['scope']['pages'] == 1


def test_debug_retrieval_does_not_reintroduce_archived_or_unpacked_sources(tmp_path):
    from backend.source_state import published_sources
    store = Store(tmp_path / 'data')
    row = source(store, tmp_path)
    value = result(row, raw_retrieval={'data': {'chunks': [{'chunk_id': row['chunk_id'], 'content': row['text']},
        {'chunk_id': 'archived', 'content': 'archived OCR'}], 'entities': [{'description': 'archived description'}]}})
    published_sources(store, value)
    assert len(value['raw_retrieval']['data']['chunks']) == 1
    assert 'archived' not in json.dumps(value['raw_retrieval'])
    store.execute('UPDATE documents SET removed=1 WHERE id=?', (row['document_id'],))
    with pytest.raises(ValueError, match='归档或变更'):
        published_sources(store, value)


@pytest.mark.asyncio
async def test_split_revalidates_first_answer_after_second_finishes(tmp_path, monkeypatch):
    store = Store(tmp_path / 'data')
    first = source(store, tmp_path)
    second = source(store, tmp_path, 'other.pdf', 'The second answer has an independent original source.')
    calls = []
    async def answer_part(self, question, **kwargs):
        calls.append(question)
        if len(calls) == 1:
            return result(first)
        store.execute('UPDATE documents SET removed=1 WHERE id=?', (first['document_id'],))
        return result(second)
    monkeypatch.setattr(ReleasedCourseAnswerService, 'query', answer_part)
    text = SimpleNamespace(store=store)
    with pytest.raises(ValueError, match='归档或变更'):
        await CoursePartsAnswerService(tmp_path, text).query('（1）第一项问题？\n（2）第二项问题？')
