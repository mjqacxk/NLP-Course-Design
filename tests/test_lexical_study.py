import copy
import json

import pytest

from research import lexical_study as study
from research.public_benchmark import sha256, write_json


def test_chunks_are_source_spans_and_do_not_split_documents():
    text = '  one\ntwo three  four\tfive six '
    chunks = list(study.word_chunks(text, 4, 1))
    assert [row[0] for row in chunks] == [0, 3]
    assert all(text[start:end] == content for _, start, end, content in chunks)
    assert chunks[-1][-1].endswith('six')
    with pytest.raises(ValueError):
        list(study.word_chunks(text, 4, 4))


def test_rank_fusion_ignores_duplicate_chunks_and_has_deterministic_ties():
    assert study.fuse(['a', 'b'], ['b', 'b', 'a']) == ['a', 'b']
    assert study.metric(['a', 'b'], ['b'])['reciprocal_source_context_rank_at_5'] == 0.5
    assert study.metric([], ['b'])['source_context_hit_at_5'] == 0


def test_source_clusters_connect_multiple_source_questions():
    rows = [{'domain': 'fixture', 'gold_documents': sources} for sources in (['a'], ['a', 'b'], ['b'], ['c'])]
    assert sorted(map(len, study.source_components(rows))) == [1, 3]
    for i, row in enumerate(rows):
        row['metrics'] = {'doc_chunk_rrf': {key: 1 for key in study.OUTCOMES},
                          'chunk_bm25': {key: int(i > 0) for key in study.OUTCOMES}}
    result = study.paired_comparison(rows, 'chunk_bm25', {'seed': 1, 'draws': 100})
    assert result['paired_questions'] == 4 and result['source_components'] == 2
    assert result['outcomes']['source_context_hit_at_5']['mean_difference'] == 0.25


def test_exact_overlap_removes_question_or_source_leakage():
    queries = [{'question': q, 'gold_documents': docs} for q, docs in [('Same Q', ['new']), ('Other Q', ['old']), ('Fresh', ['new'])]]
    kept, excluded = study.overlap_filter(queries, [{'question': 'same  q'}], {'same-sha'}, [{'id': 'old', 'sha256': 'same-sha'}])
    assert [row['question'] for row in kept] == ['Fresh']
    assert {row['exclusion_reason'] for row in excluded} == {'identical_question', 'identical_source'}


def fixture_study(tmp_path, monkeypatch):
    from tests.test_public_benchmark import public_fixture
    from research import public_benchmark as public

    public_fixture(tmp_path, monkeypatch)
    public.prepare(tmp_path)
    config = json.loads((study.ROOT / 'research/configs/lexical_study_v1.json').read_text('utf-8'))
    config['development_domains'] = ['cs', 'mix']
    config['uncertainty']['draws'] = 100
    content = '\n'.join(json.dumps({'context': 'Biology fixture evidence alpha beta', 'input': question, 'context_id': 'fixture'})
                        for question in ('What is biology fixture evidence?', 'What is a corpus?')) + '\n'
    import hashlib

    config['heldout'] = {'domain': 'biology', 'file': {'name': 'biology.jsonl', 'bytes': len(content.encode()),
                                                    'sha256': hashlib.sha256(content.encode()).hexdigest()}}
    config['chunking'] = {'size': 3, 'overlap': 1}
    spec = {'config': config, 'fixture_code_version': 1}
    monkeypatch.setattr(study, 'protocol_spec', lambda _: copy.deepcopy(spec))
    raw = study.study_base(tmp_path) / 'inputs/biology.jsonl'
    return spec, raw, content


def test_run_freezes_before_exposure_preserves_raw_and_resumes_without_rerun(tmp_path, monkeypatch):
    spec, raw, content = fixture_study(tmp_path, monkeypatch)
    folder, protocol = study.freeze(tmp_path)
    assert not protocol['holdout_raw_preexisted'] and not raw.exists()
    raw.parent.mkdir(parents=True)
    raw.write_bytes(content.encode())
    result = study.run(tmp_path)
    assert result['fresh_external_within_logged_workflow'] and result['heldout_exclusions'] == 1
    assert result['heldout']['n'] == 1 and result['model_requests'] == 0
    before = {path: path.read_bytes() for path in folder.rglob('*') if path.is_file()}
    monkeypatch.setattr(study, 'retrieve', lambda *_: pytest.fail('Completed run must not requery'))
    assert study.run(tmp_path) == result
    assert all(path.read_bytes() == value for path, value in before.items())
    spec['fixture_code_version'] = 2
    with pytest.raises(ValueError, match='changed after freezing'):
        study.check_current(tmp_path, protocol)


def test_existing_holdout_cannot_claim_fresh_test(tmp_path, monkeypatch):
    _, raw, content = fixture_study(tmp_path, monkeypatch)
    raw.parent.mkdir(parents=True)
    raw.write_bytes(content.encode())
    result = study.run(tmp_path)
    assert not result['fresh_external_within_logged_workflow']
    assert not result['primary_improvement_supported']


def test_full_run_rejects_modified_saved_index(tmp_path, monkeypatch):
    _, raw, content = fixture_study(tmp_path, monkeypatch)
    raw.parent.mkdir(parents=True)
    raw.write_bytes(content.encode())
    result = study.run(tmp_path)
    folder = tmp_path / result['raw_results_relative_folder']
    (folder / 'heldout/index.sqlite').write_bytes(b'changed')
    with pytest.raises(ValueError, match='changed'):
        study.run(tmp_path)


def test_complete_index_preserves_source_and_evidence_offsets(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    text = 'alpha beta gamma delta epsilon'
    (source / 'source.txt').write_text(text, 'utf-8')
    documents = [{'id': 'fixture', 'path': 'source.txt', 'domain': 'fixture', 'sha256': sha256(source / 'source.txt')}]
    folder = tmp_path / 'run'
    config = json.loads((study.ROOT / 'research/configs/lexical_study_v1.json').read_text('utf-8'))
    config['chunking'] = {'size': 3, 'overlap': 1}
    queries = [{'id': 'q', 'question': 'What is delta?', 'domain': 'fixture', 'gold_documents': ['fixture']}]
    result, rows = study.evaluate(folder, source, documents, queries, config)
    assert study.evaluate(folder, source, documents, queries, config)[0] == result
    assert result['methods']['chunk_bm25']['source_context_hit_at_1'] == 1
    evidence = rows[0]['best_chunk_evidence'][0]
    assert 'delta' in text[evidence['start_char']:evidence['end_char']]
    assert sha256(source / 'source.txt') == documents[0]['sha256']
    manifest = json.loads((folder / 'index.json').read_text('utf-8'))
    manifest['spec']['chunking']['size'] += 1
    write_json(folder / 'index.json', manifest)
    with pytest.raises(ValueError, match='frozen input'):
        study.evaluate(folder, source, documents, queries, config)
