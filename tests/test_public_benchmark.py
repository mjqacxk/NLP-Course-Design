"""Offline fixtures validate public-data contracts without production files or model clients."""

import io
import json
import random
from itertools import product

import pytest
from fastapi.testclient import TestClient

from research import public_benchmark as public
from research.paper_protocol import METHODS, DIMENSIONS, content_hash, validate_question_grid, pairwise_tasks, parse_judgment


def public_fixture(root, monkeypatch):
    config = {'revision': 'fixture-revision', 'repository': 'fixture-only', 'files': [],
              'official_sources': [], 'paper_documents': {domain: 2 for domain in ('cs', 'mix')}}
    directory = root / 'data/public_benchmarks/ultradomain/fixture-revision/raw'
    directory.mkdir(parents=True)
    for domain in ('cs', 'mix'):
        file = directory / (domain + '.jsonl')
        records = [
            {'context': 'Foobarkey source evidence.', 'context_id': 'a', 'input': 'What is foobarkey?', 'answers': ['fixture']},
            {'context': 'Foobarkey source evidence.', 'context_id': 'a', 'input': 'What is a corpus?', 'answers': ['fixture']},
            {'context': 'Different foobarkey observations.', 'context_id': 'b', 'input': 'What is foobarkey?', 'answers': ['fixture']},
        ]
        file.write_text(''.join(json.dumps(row) + '\n' for row in records), 'utf-8')
        config['files'].append({'domain': domain, 'name': file.name, 'bytes': file.stat().st_size, 'sha256': public.sha256(file)})
    public.write_json(root / 'research/configs/public_benchmark_sources.json', config)
    audit = {'sources': [], 'original_question_files': 0}
    monkeypatch.setattr(public, 'audit_sources', lambda *_: (audit, {'question_generation': '{description}', 'pairwise_judge': '{query} {answer1} {answer2}'}))
    return config


def test_public_preparation_deduplicates_exact_contexts_and_keeps_source_qa_separate(tmp_path, monkeypatch):
    public_fixture(tmp_path, monkeypatch)
    report = public.prepare(tmp_path)
    assert all(row['documents'] == 2 and row['source_qa'] == 3 for row in report['domains'])
    assert all(row['paper_document_count_matches'] for row in report['domains'])
    assert report['original_paper_queries'] == report['model_requests'] == 0
    folder, _ = public.prepared_folder(tmp_path)
    before = {p: p.read_bytes() for p in folder.rglob('*') if p.is_file()}
    assert public.prepare(tmp_path)['version'] == report['version']
    assert all(path.read_bytes() == content for path, content in before.items())
    diagnostic = public.lexical_diagnostic(tmp_path)
    assert all(row['unique_questions'] == 2 and row['source_qa_rows'] == 3 for row in diagnostic['domains'])
    assert all(row['source_context_hit_at_5'] == 0.5 for row in diagnostic['domains'])
    raw = [json.loads(line) for line in (tmp_path / diagnostic['raw_relative_path']).read_text('utf-8').splitlines()]
    assert len(raw[0]['gold_documents']) == 2
    proposal = public.paper_plan(tmp_path)
    assert proposal['lower_bound_answer_requests'] == 2 * 125 * 5
    assert proposal['lower_bound_pairwise_judge_requests'] == 2 * 125 * 4 * 2
    assert not proposal['authorized'] and not proposal['course_gold_required']
    assert proposal['budget']['request_cap'] == 0 and proposal['questions_acquired'] == 0
    assert public.paper_plan(tmp_path) == proposal


def test_corrupt_prepared_data_cannot_pass_full_verification(tmp_path, monkeypatch):
    public_fixture(tmp_path, monkeypatch)
    public.prepare(tmp_path)
    folder, _ = public.prepared_folder(tmp_path)
    next((folder / 'documents').rglob('*.txt')).write_text('changed', 'utf-8')
    with pytest.raises(ValueError, match='prepared file changed'):
        public.verify_prepared(folder)
    assert public.read_status(tmp_path)['state'] == 'not_prepared'


def test_missing_context_is_not_silently_skipped(tmp_path):
    raw = tmp_path / 'raw.jsonl'
    raw.write_text(json.dumps({'input': 'fixture', 'context': ''}), 'utf-8')
    with pytest.raises(ValueError, match='no usable context'):
        public.normalize_domain(raw, 'fixture', tmp_path)


class Response(io.BytesIO):
    def __init__(self, data, status=200, headers=None):
        super().__init__(data)
        self.status, self.headers = status, headers or {}


def test_download_resumes_and_validates_before_publication(tmp_path):
    file = tmp_path / 'fixture.jsonl'
    content = b'fixture-public-data'
    partial = file.with_suffix('.jsonl.part')
    partial.write_bytes(content[:5])
    spec = {'name': file.name, 'bytes': len(content), 'sha256': __import__('hashlib').sha256(content).hexdigest()}

    def opener(request, timeout):
        assert request.get_header('Range') == 'bytes=5-'
        return Response(content[5:], 206, {'Content-Range': f'bytes 5-{len(content)-1}/{len(content)}'})

    assert public.download('https://fixture.invalid', file, spec, opener=opener) == spec['sha256']
    assert file.read_bytes() == content and not partial.exists()
    assert public.download('https://fixture.invalid', file, spec, opener=lambda *_a, **_k: pytest.fail('No network for verified data'))


def test_bad_download_does_not_publish_and_complete_partial_needs_no_network(tmp_path):
    import hashlib
    content = b'correct'
    file = tmp_path / 'fixture.jsonl'
    spec = {'name': file.name, 'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}
    with pytest.raises(ValueError, match='SHA-256'):
        public.download('https://fixture.invalid', file, spec, opener=lambda *_a, **_k: Response(b'incorct'), attempts=1)
    assert not file.exists()
    file.with_suffix('.jsonl.part').write_bytes(content)
    assert public.download('https://fixture.invalid', file, spec, opener=lambda *_a, **_k: pytest.fail('Already complete'))


def questions():
    return [{'id': f'fixture-{u}-{t}-{q}', 'user': u, 'task': t, 'slot': q,
             'question': f'[FIXTURE] Compare evidence for user {u} task {t} question {q}?'}
            for u, t, q in product(range(1, 6), repeat=3)]


def answers(rows):
    return [{'method': method, 'question_id': q['id'], 'question_sha256': content_hash(q['question']),
             'status': 'success', 'answer': f'[FIXTURE] {method} answer for ' + q['id']}
            for method, q in product(METHODS, rows)]


@pytest.mark.parametrize('change', ['count', 'duplicate_question', 'duplicate_position'])
def test_invalid_paper_question_grid_rejected(change):
    rows = questions()
    if change == 'count':
        rows.pop()
    elif change == 'duplicate_question':
        rows[-1]['question'] = rows[0]['question']
    else:
        rows[-1].update(user=1, task=1, slot=1)
    with pytest.raises(ValueError):
        validate_question_grid(rows)


def test_paper_pairwise_tasks_bind_questions_and_answers_and_swap_labels():
    rows = questions()
    output = answers(rows)
    first = pairwise_tasks(rows, output, '{query} | {answer1} | {answer2}')
    random.Random(123).shuffle(output)
    assert pairwise_tasks(rows, output, '{query} | {answer1} | {answer2}') == first
    assert len(first) == len({row['id'] for row in first}) == 1000
    assert first[0]['order'] == ['naive', 'lightrag'] and first[1]['order'] == ['lightrag', 'naive']
    judgment = {dimension: {'Winner': 'Answer 1', 'Explanation': '[FIXTURE]'} for dimension in DIMENSIONS}
    assert parse_judgment(first[0], judgment)['winners']['Diversity'] == 'naive'
    assert parse_judgment(first[1], judgment)['winners']['Diversity'] == 'lightrag'
    judgment.pop('Diversity')
    with pytest.raises(ValueError, match='Diversity'):
        parse_judgment(first[0], judgment)


@pytest.mark.parametrize('change', ['missing', 'duplicate', 'wrong_question'])
def test_paper_answers_cannot_silently_truncate_or_misalign(change):
    rows = questions()
    output = answers(rows)
    if change == 'missing':
        output.pop()
    elif change == 'duplicate':
        output.append(output[0])
    else:
        output[0]['question_sha256'] = 'changed'
    with pytest.raises(ValueError):
        pairwise_tasks(rows, output, '{query} {answer1} {answer2}')


def test_public_api_and_course_gold_remain_separate_and_read_only(tmp_path, monkeypatch):
    from tests.test_rectification import corpus
    from backend.main import create_app

    settings, store, _, gold, _, _ = corpus(tmp_path)
    public_fixture(settings.root, monkeypatch)
    public.prepare(settings.root)
    with TestClient(create_app(settings)) as client:
        before = public.sha256(store.path)
        summary = client.get('/api/research').json()
        assert summary['public_benchmark']['state'] == 'prepared'
        detail = client.get('/api/research/public-benchmark').json()
        assert not detail['plan']['authorized'] and not detail['plan']['course_gold_required']
        assert summary['review']['approved_answerable'] == 0
        assert public.sha256(store.path) == before
        assert all(row['revision'] == 0 for row in gold.listing()['items'])
