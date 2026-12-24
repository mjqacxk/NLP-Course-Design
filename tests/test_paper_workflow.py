import pytest

from research import paper_workflow as work
from research.paper_protocol import DIMENSIONS, pairwise_tasks
from research.public_benchmark import sha256, write_json
from tests.test_public_benchmark import public_fixture, questions, answers


def prepared(tmp_path, monkeypatch):
    from research.public_benchmark import prepare
    public_fixture(tmp_path, monkeypatch)
    return prepare(tmp_path)


def markdown():
    lines = []
    for user in range(1, 6):
        lines.append(f'- **User {user}:** fixture')
        for task in range(1, 6):
            lines.append(f'  - Task {task}: fixture')
            for slot in range(1, 6):
                lines.append(f'    - Question {slot}: fixture question {user} {task} {slot}?')
    return '\n'.join(lines)


def test_markdown_import_never_fills_missing_questions():
    rows = work.parse_questions(markdown(), 'cs')
    assert len(rows) == 125 and rows[-1]['id'] == 'cs-5-5-5'
    with pytest.raises(ValueError):
        work.parse_questions(markdown().replace('    - Question 5: fixture question 5 5 5?', ''), 'cs')


def test_generation_description_repairs_empty_upstream_tail_and_records_short_policy():
    assert work.description_spans(10000, 1000) == [(1000, 2000), (8000, 9000)]
    assert work.description_spans(3000, 1000) == [(0, 3000)]
    assert all(end > start for start, end in work.description_spans(10000, 1000))


def test_public_question_versions_bind_inputs_and_do_not_create_course_gold(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    source = tmp_path / 'questions.md'
    source.write_text(markdown(), 'utf-8')
    folder, manifest = work.freeze_questions(source, 'cs', 'agent_authored', '[FIXTURE] offline import', tmp_path)
    assert not manifest['spec']['course_gold'] and manifest['spec']['origin'] == 'agent_authored'
    assert work.load_questions(folder)[0] == manifest
    assert work.freeze_questions(source, 'cs', 'agent_authored', '[FIXTURE] offline import', tmp_path)[0] == folder
    (folder / 'questions.jsonl').write_text('{}', 'utf-8')
    with pytest.raises(ValueError, match='file changed'):
        work.load_questions(folder)
    assert not (tmp_path / 'data/stage6_review.sqlite').exists()


def test_regenerated_questions_need_traceable_model_response(tmp_path, monkeypatch):
    resources = prepared(tmp_path, monkeypatch)
    source = tmp_path / 'questions.md'
    source.write_text(markdown(), 'utf-8')
    with pytest.raises(ValueError, match='generation manifest'):
        work.freeze_questions(source, 'cs', 'regenerated', '[FIXTURE]', tmp_path)
    provenance = {'domain': 'cs', 'corpus_version': resources['version'], 'response_sha256': sha256(source),
                  'model': '[FIXTURE]', 'generated_at': 'fixture-only', 'prompt_sha256': 'fixture'}
    file = tmp_path / 'generation.json'
    write_json(file, provenance)
    folder, manifest = work.freeze_questions(source, 'cs', 'regenerated', '[FIXTURE]', tmp_path, file)
    assert folder.exists() and manifest['spec']['generation_provenance'] == provenance


def test_complete_judge_exports_are_stable_and_partial_results_keep_denominators(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    source = tmp_path / 'questions.md'
    source.write_text(markdown(), 'utf-8')
    folder, _ = work.freeze_questions(source, 'cs', 'agent_authored', '[FIXTURE]', tmp_path)
    _, records = work.load_questions(folder)
    answer_file = tmp_path / 'answers.jsonl'
    work.write_rows(answer_file, answers(records))
    output = tmp_path / 'judge'
    manifest = work.export_judging(folder, answer_file, output, tmp_path)
    assert manifest['planned_tasks'] == 1000 and not manifest['authorized']
    assert work.export_judging(folder, answer_file, output, tmp_path) == manifest
    tasks = work.rows(output / 'tasks.jsonl')
    good = {key: {'Winner': 'Answer 1', 'Explanation': '[FIXTURE]'} for key in DIMENSIONS}
    responses = [{'task_id': tasks[i]['id'], 'status': 'success', 'output': good} for i in (0, 1)]
    responses += [{'task_id': tasks[2]['id'], 'status': 'error', 'error': 'fixture'}]
    report = work.summarize_judging(tasks, responses, draws=100)
    result = report['baselines']['naive']['Diversity']
    assert result['planned_question_pairs'] == 125 and result['complete_question_pairs'] == 1
    assert result['lightrag_win_fraction'] == 0.5 and result['order_inconsistent_pairs'] == 1
    assert report['task_states'] == {'success': 2, 'error': 1, 'not_run': 997}
    broken = dict(good)
    broken.pop('Diversity')
    responses.append({'task_id': tasks[3]['id'], 'status': 'success', 'output': broken})
    assert work.summarize_judging(tasks, responses)['task_states']['parse_error'] == 1
    with pytest.raises(ValueError, match='duplicated'):
        work.summarize_judging(tasks, responses + [responses[0]])


def test_journal_resume_does_not_repeat_known_or_unknown_requests(tmp_path):
    folder = tmp_path / 'journal'
    tasks = [{'id': str(i), 'prompt': 'fixture'} for i in range(4)]
    calls = []

    def execute(task):
        calls.append(task['id'])
        if task['id'] == '1':
            raise RuntimeError('fixture failure')
        return '[FIXTURE]'

    work.journal_execute(folder, tasks, execute, max_jobs=2)
    write_json(folder / '2.json', {'task_id': '2', 'status': 'unknown'})
    (folder / 'STOP').touch()
    work.journal_execute(folder, tasks, execute)
    assert calls == ['0', '1']
    (folder / 'STOP').unlink()
    rows = work.journal_execute(folder, tasks, execute)
    assert calls == ['0', '1', '3'] and len(rows) == 4
    assert {r['status'] for r in rows} == {'success', 'error', 'unknown'}
    with pytest.raises(ValueError, match='configuration changed'):
        work.journal_execute(folder, tasks + [{'id': '4'}], execute)


def test_no_judgments_produce_null_scores():
    tasks = pairwise_tasks(questions(), answers(questions()), '{query} {answer1} {answer2}')
    report = work.summarize_judging(tasks, [])
    assert all(row['lightrag_win_fraction'] is None for row in report['baselines']['naive'].values())


def test_preflight_does_not_promote_imported_questions_to_original_or_gold(tmp_path, monkeypatch):
    prepared(tmp_path, monkeypatch)
    source = tmp_path / 'questions.md'
    source.write_text(markdown(), 'utf-8')
    work.freeze_questions(source, 'cs', 'author_release_unverified', '[FIXTURE] unverified author artifact', tmp_path)
    result = work.readiness(tmp_path)
    assert len(result['question_versions']) == 1
    assert result['original_paper_questions_confirmed'] == 0 and not result['authorized']
    assert result['question_versions'][0]['original_paper_authenticity'] == 'not_independently_verified'
    assert result['adapters']['graphrag'] == 'not_implemented'


@pytest.mark.asyncio
async def test_public_adapter_uses_official_core_and_persists_sources(tmp_path):
    from research.paper_core import PublicCore
    from tests.test_official_lightrag import FixtureProvider

    provider = FixtureProvider()
    kwargs = {'corpus_version': 'fixture-only', 'llm': provider.llm, 'embed': provider.embed,
              'llm_model': 'fixture-only', 'embedding_model': 'fixture-only', 'dimension': 32}
    service = PublicCore(tmp_path / 'core', **kwargs)
    try:
        state = await service.index_document('fixture-doc', '[FIXTURE] HMM and CRF are sequence models. Shared public adapter fixture.')
        assert not state['reused']
        calls = len(provider.calls)
        assert (await service.index_document('fixture-doc', '[FIXTURE] HMM and CRF are sequence models. Shared public adapter fixture.'))['reused']
        assert len(provider.calls) == calls
        for method in ('naive', 'lightrag'):
            row = await service.retrieve('Compare HMM and CRF sequence models', method)
            assert row['citations'][0]['document_id'] == 'fixture-doc'
            assert bool(row['data']['entities']) == (method == 'lightrag')
        await service.close()
        service = PublicCore(tmp_path / 'core', **kwargs)
        assert (await service.retrieve('Compare HMM and CRF sequence models', 'naive'))['citations']
        with pytest.raises(ValueError, match='only official'):
            await service.retrieve('fixture', 'graphrag')
    finally:
        await service.close()
    with pytest.raises(ValueError, match='configuration changed'):
        PublicCore(tmp_path / 'core', **{**kwargs, 'dimension': 64})
