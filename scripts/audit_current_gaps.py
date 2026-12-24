"""Reproduce current audit findings without model calls or changing live data.

Run from the repository root: .venv/Scripts/python.exe -X utf8 -m scripts.audit_current_gaps
All fault injection uses temporary files, mocked services, or in-memory copies.
These probes record defects; they are not regression tests that certify correctness.
"""

import asyncio
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch
import zipfile

import httpx
import pymupdf
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def checksum(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')


def source(ident='a' * 24, page=1, text='BERT uses masked language modeling.'):
    return dict(document_id=ident, page_start=page, page_end=page, text=text,
                chunk_id=f'{ident}-{page}', name='lesson.pdf', title='Lesson',
                document_sha256='0' * 64,
                url=f'/api/documents/{ident}/file#page={page}')


def answer(row=None):
    row = row or source()
    return dict(answer='answer', citations=[row], evidence=[row], raw_answer=None,
                index_id='index', scope={'id': 'index'}, mode='course_text',
                method='test', policy='test', model='mock', answer_cache_hit=True,
                usage_before={'requests': 2}, usage_after={'requests': 2},
                context={'context_tokens': 100, 'budget': 2800},
                timings={'total_s': .1, 'retrieval_s': .02})


def quote_and_contract(_):
    from backend.answer_release import citation_contract, verified_quotes
    from backend.course_answer import parse_answer
    row = source()
    raw = json.dumps({'answer': 'BERT has 999 trillion parameters.[C1]', 'citations': ['C1']})
    parsed, citations = parse_answer(raw, [row])
    literal = verified_quotes(json.dumps({'quotes': [{'source': 'C1', 'quote': row['text']}]}), [row])
    assert citation_contract(raw) and len(citations) == 1 and len(literal) == 1
    return {'unsupported_claim_passes_format_contract': True, 'accepted_answer': parsed,
            'literal_quote_for_parameter_question': literal,
            'note': 'Synthetic parser counterexample, not a measured hallucination rate.'}


def page_guard(_):
    from backend.course_parts import requested_page
    index = SimpleNamespace(sources=[{**source(), 'name': 'lesson.pdf'}],
                            visible_scope=lambda allowed: {'id': 'index'})
    text = SimpleNamespace(index=lambda: index, allowed=lambda index: {'a' * 24})
    variants = ['《lesson.pdf》PDF 物理第 1 页，请解释 BERT，仅使用这一页。',
                '《lesson.pdf》PDF 物理第 1 页，请解释 BERT，仅使用这一页？',
                '请只根据《lesson.pdf》第 1 页回答 BERT 是什么？']
    recognized = [requested_page(text, q) is not None for q in variants]
    assert recognized == [True, False, False]
    return {'questions': variants, 'page_guard_recognized': recognized}


async def split_page_guard(tmp):
    from backend.answer_release import ReleasedCourseAnswerService
    from backend.course_parts import CoursePartsAnswerService
    index = SimpleNamespace(sources=[{**source(), 'name': 'lesson.pdf'}],
                            visible_scope=lambda allowed: {'id': 'index'})
    text = SimpleNamespace(index=lambda: index, allowed=lambda index: {'a' * 24})
    service = CoursePartsAnswerService(tmp, text)
    wrong = answer(source(page=2))
    question = '（1）《lesson.pdf》PDF 物理第 1 页，请解释 BERT，仅使用这一页？\n（2）什么是注意力？'
    with patch.object(ReleasedCourseAnswerService, 'query', new=AsyncMock(return_value=wrong)) as reader:
        result = await service.query(question)
    assert reader.await_count == 2 and result['citations'][0]['page_start'] == 2
    return {'question': question, 'reader_calls': reader.await_count,
            'requested_page': 1, 'returned_page': 2, 'method': result['method']}


async def repair_sources_and_usage(tmp):
    from backend.answer_release import ReleasedCourseAnswerService
    from backend.course_answer import CourseAnswerService
    first, stale = source(), source('b' * 24, text='An archived source still contains this long original quote.')
    base = answer(first)
    base.update(evidence=[first, stale], raw_answer=json.dumps({'answer': 'Uncited', 'citations': ['C1']}))
    store = SimpleNamespace(document=Mock(side_effect=AssertionError('New source should be checked')))
    service = ReleasedCourseAnswerService(tmp, SimpleNamespace(store=store))
    client = Mock()
    client.chat.return_value = json.dumps({'quotes': [{'source': 'C2', 'quote': stale['text']}]})
    client.stats.return_value = {'requests': 1}
    with patch.object(CourseAnswerService, 'query', new=AsyncMock(return_value=base)), \
            patch('backend.answer_release.LocalModelSession', return_value=client):
        result = await service.query('question')
    assert result['citations'][0]['document_id'] == stale['document_id']
    assert store.document.call_count == 0 and result['answer_cache_hit']
    return {'initial_cited_document': first['document_id'], 'repair_cited_document': stale['document_id'],
            'new_source_revalidation_calls': store.document.call_count, 'repair_model_calls': client.chat.call_count,
            'reported_answer_cache_hit': result['answer_cache_hit'], 'reported_usage_after': result['usage_after'],
            'separate_repair_usage': result['citation_repair_usage'],
            'note': 'Initial validated result is mocked; the real repair and release wrapper run.'}


async def archived_graph(tmp):
    from backend.course_demo import CourseDemo
    from backend.reviewed_course import ReviewedCourseDemo
    from backend.store import Store
    store = Store(tmp / 'data')
    original = tmp / 'lesson.pdf'
    original.write_bytes(b'%PDF-1.7 audit fixture')
    doc = store.register(original)
    store.execute("UPDATE documents SET removed=1,status='parsed' WHERE id=?", (doc['id'],))
    target = tmp / 'index'
    row = source(doc['id'])
    row['document_sha256'] = doc['sha256']
    put(target / 'sources.json', [row])
    service = ReviewedCourseDemo(tmp, enabled=True)
    service.client = SimpleNamespace(stats=lambda: {'requests': 0})
    service.get = AsyncMock(return_value=(None, target))
    service.lexical = lambda folder, question: [row['chunk_id']]
    result = await service.query('BERT', method='bm25', search_only=True)
    assert result['citations'][0]['document_id'] == doc['id']
    assert store.rows('SELECT removed FROM documents')[0]['removed'] == 1
    return {'catalog_document_removed': True, 'returned_citations': len(result['citations']),
            'returned_document_id': doc['id'], 'real_query_implementation': CourseDemo.query.__qualname__}


def graph_manifest(tmp):
    from backend.course_demo import WORKSPACE, CourseDemo
    from backend.reviewed_course import ReviewedCourseDemo
    target = tmp / 'data/course_design/reviewed/index'
    graph = target / 'graph' / WORKSPACE / 'graph_chunk_entity_relation.graphml'
    graph.parent.mkdir(parents=True)
    graph.write_text('<graphml/>', encoding='utf-8')
    put(target / 'ready.json', {'release_id': 'release', 'graph_sha256': checksum(graph)})
    put(tmp / 'data/course_design/reviewed-active.json', {'folder': target.relative_to(tmp).as_posix(), 'release_id': 'release'})
    put(target / 'sources.json', [{'text': 'altered sources after publication'}])
    service = ReviewedCourseDemo(tmp, enabled=True)
    with patch('backend.reviewed_course.release', return_value={'id': 'release'}):
        folder, _ = service.serving_folder()
        with patch.object(CourseDemo, 'status', return_value={'enabled': True, 'ready': False, 'reason': 'parent missing'}):
            status = service.status()
    assert folder == target and status['reviewed'] and not status['ready']
    return {'modified_sources_without_checksum_are_accepted': True,
            'valid_serving_index_inherits_parent_not_ready': status}


async def concurrent_history(tmp):
    from backend.chat_runs import ChatRuns
    from backend.store import Store, now
    store = Store(tmp / 'data')
    store.execute('INSERT INTO conversations VALUES (?,?,?)', ('conversation', 'old', now()))
    for role, content in [('user', 'previous question'), ('assistant', 'previous answer')]:
        store.execute('INSERT INTO messages(conversation_id,role,content,metadata,created_at) VALUES (?,?,?,?,?)',
                      ('conversation', role, content, '{}', now()))
    histories = {}

    async def query(question, **kwargs):
        histories[question] = kwargs['history']
        value = answer()
        value.update(citation_validation='literal_excerpt_checked', citation_repair_usage={'requests': 1})
        return value

    tasks = set()
    runs = ChatRuns(store, SimpleNamespace(status=lambda: {'available': True}, query=query), tasks)
    runs.start('1' * 32, 'question A', 'conversation')
    runs.start('2' * 32, 'question B', 'conversation')
    await asyncio.gather(*list(tasks))
    assert any(row['content'] == 'question A' for row in histories['question A'])
    assert not any(row['content'] == 'previous question' for row in histories['question A'])
    metadata = runs.get('1' * 32)['result']['metadata']
    assert 'citation_validation' not in metadata and 'citation_repair_usage' not in metadata
    return {'histories': histories, 'first_run_state': runs.get('1' * 32)['state'],
            'persisted_metadata_keys': sorted(metadata),
            'note': 'Both requests reserve the same conversation before execution, without model calls.'}


def stale_owner(tmp):
    from backend.chat_runs import ChatRuns
    from backend.store import Store
    store = Store(tmp / 'data')
    runs = ChatRuns(store, None, set())
    row, _ = runs.reserve('3' * 32, 'abandoned question', 'old')
    ChatRuns(store, None, set())
    state = runs.get(row['id'])['state']
    assert state == 'queued'
    return {'no_task_exists_for_record': True, 'owner_pid_is_alive': os.getpid(), 'state_after_recovery': state,
            'note': 'Models an orphan record whose PID belongs to a live process; does not claim actual PID reuse occurred.'}


def failed_cache(tmp):
    from research.local_reproduction_client import LocalReproductionClient
    calls = []

    def respond(request):
        calls.append(1)
        return httpx.Response(503, json={'error': 'temporary unavailable'}) if len(calls) == 1 else httpx.Response(
            200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': 'ok'}}],
                       'usage': {'prompt_tokens': 5, 'completion_tokens': 1}})

    client = LocalReproductionClient(tmp, transport=httpx.MockTransport(respond))
    errors = []
    for _ in range(2):
        try:
            client.chat([{'role': 'user', 'content': 'same question'}], max_tokens=10)
        except Exception as error:
            errors.append(type(error).__name__ + ': ' + str(error))
    assert len(calls) == 1 and len(errors) == 2
    return {'transport_calls_after_two_attempts': len(calls), 'errors': errors,
            'ledger': client.stats(), 'note': 'The second transport response would succeed but is never requested.'}


def json_race(tmp):
    from research.reproduction_io import write_json
    target = tmp / 'value.json'
    temporary = target.with_suffix('.json.tmp')
    barrier = threading.Barrier(2)
    original = Path.write_text
    original_replace = Path.replace
    first_replaced = threading.Event()
    local = threading.local()

    def synchronized_write(path, *args, **kwargs):
        if path == temporary:
            local.first = '"writer": 0' in args[0]
            # Close each real write before allowing either writer to replace the shared file.
            with write_lock:
                value = original(path, *args, **kwargs)
            barrier.wait(timeout=10)
            return value
        return original(path, *args, **kwargs)

    def ordered_replace(path, destination):
        if path == temporary:
            if not local.first:
                assert first_replaced.wait(timeout=10)
            try:
                return original_replace(path, destination)
            finally:
                if local.first:
                    first_replaced.set()
        return original_replace(path, destination)

    write_lock = threading.Lock()
    failures = []
    with patch.object(Path, 'write_text', synchronized_write), \
            patch.object(Path, 'replace', ordered_replace), ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(write_json, target, {'writer': i}) for i in range(2)]
        for future in futures:
            try:
                future.result()
            except Exception as error:
                failures.append(type(error).__name__)
    assert failures == ['FileNotFoundError'], repr(failures)
    return {'writers': 2, 'failures': failures, 'retained_value': read(target),
            'note': 'Controlled interleaving of two actual writes to the same shared .tmp filename.'}


def merged_diagnostics(_):
    from backend.course_parts import merge_parts
    left, right = answer(), answer(source('b' * 24))
    right['context']['context_tokens'] = 200
    merged = merge_parts([left, right])
    assert merged['context']['context_tokens'] == 100 and len(merged['evidence']) == 2
    return {'part_context_tokens': [100, 200], 'reported_context_tokens': merged['context']['context_tokens'],
            'reported_stage_timings': merged['timings'], 'second_part_stage_timings': right['timings']}


def combined_catalog(_):
    from backend.round_status import rounds_router
    app = FastAPI()
    app.include_router(rounds_router(ROOT))
    with TestClient(app) as client:
        response = client.get('/api/course-rounds/dataset/latest')
    assert response.status_code == 200
    value = response.json()
    assert value['manifest']['n'] != len(value['questions'])
    return {'manifest_id': value['manifest']['id'], 'manifest_n': value['manifest']['n'],
            'actual_questions': len(value['questions']), 'added_practice_count': value['added_practice_count']}


def unbound_rule_summary(tmp):
    from backend.followup_status import followup_snapshot
    folder = tmp / 'research/course_bridge_validation/version'
    put(folder / 'results.json', {'summary': {'both': {'raw_correct': 1}}})
    digest = checksum(folder / 'results.json')
    put(folder.parent / 'active.json', {'folder': folder.relative_to(tmp).as_posix(), 'results_sha256': digest})
    put(folder / 'rule-replay.json', {'model_results_sha256': digest, 'summary': {'both': {'correct': 999}}})
    result = followup_snapshot(tmp)['course_bridge_validation']['rules']
    assert result['both']['correct'] == 999
    return {'accepted_rule_correct_count': result['both']['correct'], 'rule_replay_own_checksum_required': False}


def partial_verifier(_):
    import research.verify_course_followup as verifier
    import research.bc_reader_study as reader
    original = verifier.folder
    injected = {}

    def altered(name):
        folder, data = original(name)
        if name == 'paper_equal_supplement':
            data['summary']['graph_supplement']['grounded_answer'] = 999
        if name == 'course_bridge_validation':
            data['summary']['both']['raw_correct'] = 999
        return folder, data

    cases = [r for r in read(reader.SOURCE / 'expanded-course-silver.json') if r['type'] == 'cross_chapter']
    with patch.object(verifier, 'folder', altered), \
            patch.object(verifier, 'prepare', return_value=(None, None, cases, None, None)), \
            patch.object(verifier, 'write_json', side_effect=lambda path, data: injected.update(data)), \
            contextlib.redirect_stdout(io.StringIO()):
        verifier.verify()
    assert injected['passed']
    return {'changed_in_memory_only': {'paper_graph_grounded_answer': 999, 'bridge_both_raw_correct': 999},
            'verification_still_passed': injected['passed'], 'persisted_real_results_changed': False,
            'note': 'Validates that these two summaries are not recomputed; file and receipt hash checks are separate.'}


def duplicate_repair(tmp):
    from backend.config import Settings
    from backend.main import create_app
    doc = pymupdf.open()
    doc.new_page().insert_text((40, 50), 'Audit document')
    content = doc.tobytes()
    doc.close()
    settings = Settings(root=tmp, data_dir=tmp / 'data')
    settings.course_demo_enabled = settings.enabled = settings.embed_enabled = False
    app = create_app(settings)
    original = tmp / 'original.pdf'
    original.write_bytes(content)
    registered = app.state.store.register(original)
    original.unlink()
    with TestClient(app) as client:
        response = client.post('/api/documents/upload', files={'file': ('recovered.pdf', content, 'application/pdf')})
        download = client.get(f'/api/documents/{registered["id"]}/file')
    assert response.status_code == 202 and response.json()['duplicate']
    assert not Path(app.state.store.document(registered['id'])['path']).exists()
    return {'reupload': response.json(), 'download_status_after_reupload': download.status_code,
            'canonical_source_exists': False, 'uploaded_copies_remaining': len(list((tmp / 'data/uploads').glob('*')))}


def unrelated_rule_dependency(tmp):
    from backend.course_rule_lab import RULES, source_rules
    file = tmp / 'fixture.pdf'
    file.write_bytes(b'%PDF-1.7 audit fixture')
    rows = []
    docs = {}
    for i, (name, (lecture, page, begin, end)) in enumerate(RULES.items()):
        row = source(f'{i:024x}', page, begin + '\nfixture\n' + end)
        row.update(name=lecture + 'lesson.pdf', document_sha256=checksum(file))
        rows.append(row)
        docs[row['document_id']] = {'path': str(file), 'sha256': checksum(file), 'removed': 0}
        if name == 'bigram':
            missing = row['document_id']
    put(tmp / 'data/course_text/active.json', {'id': '1' * 24})

    def document(ident):
        if ident == missing:
            raise KeyError('bigram document archived')
        return docs[ident]

    with patch('backend.course_rule_lab.CourseTextIndex', return_value=SimpleNamespace(sources=rows)):
        try:
            source_rules(tmp, SimpleNamespace(document=document))
        except KeyError as error:
            message = str(error)
        else:
            raise AssertionError('Expected unrelated rule dependency to fail')
    return {'requested_exercise': 'bpe_huffman', 'missing_rule': 'bigram', 'load_error': message,
            'all_required_bpe_huffman_sources_available': True}


def wheel_contents(tmp):
    shutil.copytree(ROOT / 'backend', tmp / 'backend', ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT / 'pyproject.toml', tmp / 'pyproject.toml')
    result = subprocess.run([sys.executable, '-m', 'pip', 'wheel', '.', '--no-deps', '--no-build-isolation',
                             '--no-index', '--wheel-dir', 'dist'], cwd=tmp, capture_output=True, text=True,
                            encoding='utf-8', errors='replace', timeout=60)
    if result.returncode:
        raise RuntimeError(result.stdout[-2000:] + result.stderr[-2000:])
    wheel = next((tmp / 'dist').glob('*.whl'))
    with zipfile.ZipFile(wheel) as archive:
        files = archive.namelist()
    assert 'backend/answer_release.py' in files and not any(p.startswith('research/') for p in files)
    return {'wheel_name': wheel.name, 'backend_present': True, 'research_present': False,
            'required_runtime_imports': ['research.local_reproduction_client_v2', 'research.course_bridge_rules'],
            'build_network_used': False}


def main():
    from research.reproduction_io import now
    protected = [ROOT / 'backend/course_answer.py', ROOT / 'backend/source_focus.py',
                 ROOT / 'backend/facet_reader.py', ROOT / 'research/bc_reader_study.py']
    for name in ('course_reader_fair', 'course_line_reader', 'course_bridge_validation', 'paper_equal_supplement'):
        pointer = ROOT / 'research' / name / 'active.json'
        protected += [pointer, ROOT / read(pointer)['folder'] / 'results.json']
    before = {p.relative_to(ROOT).as_posix(): checksum(p) for p in protected}
    probes = [quote_and_contract, page_guard, split_page_guard, repair_sources_and_usage, archived_graph,
              graph_manifest, concurrent_history, stale_owner, failed_cache, json_race, merged_diagnostics,
              combined_catalog, unbound_rule_summary, partial_verifier, duplicate_repair,
              unrelated_rule_dependency, wheel_contents]
    results = {}
    with tempfile.TemporaryDirectory(prefix='nlp-gap-audit-') as temp:
        for i, probe in enumerate(probes, 1):
            folder = Path(temp) / probe.__name__
            folder.mkdir()
            try:
                value = probe(folder)
                if asyncio.iscoroutine(value):
                    value = asyncio.run(value)
                results[probe.__name__] = {'reproduced': True, 'evidence': value}
                print(f'{i:02}/{len(probes)} {probe.__name__}: reproduced', flush=True)
            except Exception as error:
                results[probe.__name__] = {'reproduced': False, 'error': type(error).__name__ + ': ' + str(error)}
                print(f'{i:02}/{len(probes)} {probe.__name__}: ERROR {error}', flush=True)
    after = {p.relative_to(ROOT).as_posix(): checksum(p) for p in protected}
    assert before == after, 'Protected source or result files changed'
    output = {'at': now(), 'purpose': 'Audit counterexamples, not fixed-behavior tests',
              'probes': results, 'protected_files_unchanged': True, 'protected_sha256': before,
              'real_model_requests': 0, 'paid_api_requests': 0,
              'script_sha256': checksum(Path(__file__))}
    path = ROOT / 'research/current_gap_audit/2026-11-09/reproduction.json'
    put(path, output)
    print(f'Output: {path}', flush=True)
    if not all(p['reproduced'] for p in results.values()):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
