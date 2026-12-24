import copy
import json

import pytest

from research import course_analysis as analysis
from research import course_grade as grade
from research import course_study as study
from research import confirmation_study as public
from research.reproduction_io import write_json


def fixture_corpus():
    return [{'id': 'fixture-course-p3', 'document_id': 'fixture-pdf', 'physical_page': 3,
        'title': '[FIXTURE] lecture · PDF物理第3页', 'text': '[FIXTURE] original prose\n[FIXTURE] another original statement',
        'sentences': ['[FIXTURE] original prose', '[FIXTURE] another original statement'],
        'original_ocr_line_numbers': [0, 7], 'ocr_sha256': 'fixture-raw-ocr-sha', 'pdf_sha256': 'fixture-pdf-sha',
        'pdf_url': '/fixture-only.pdf#page=3', 'image_url': '/fixture-only-page.png'}]


def fixture_reference(refusal=False):
    return {'reference_answer': '[FIXTURE] reference', 'expected_refusal': refusal,
        'source_ids': ['fixture-absent-page' if refusal else 'fixture-course-p3'],
        'required_points': [] if refusal else [{'id': 'p0'}, {'id': 'p1'}],
        'evidence': [] if refusal else [{'source_id': 'fixture-course-p3', 'start_line': 7, 'end_line': 7}]}


def fixture_grades():
    return {role: {'covered_point_ids': ['p0', 'p1'], 'unsupported_claims': [], 'source_claim_consistent': True,
                   'explicit_refusal': True, 'respects_requested_page': True, 'reason': '[FIXTURE] checked'} for role in grade.ROLES}


def test_course_execution_cannot_start_before_validation_and_label_freezing(tmp_path):
    write_json(tmp_path / 'research/completion/validation_study_pointer.json', {'id': 'fixture', 'folder': 'data/validation'})
    write_json(tmp_path / 'research/completion/validation_study_status.json', {'id': 'fixture', 'complete': False, 'outcomes': 0})
    with pytest.raises(ValueError, match='Complete all200 validation questions'):
        study.prepare(tmp_path)
    assert not (tmp_path / 'data').exists()


def test_common_engine_keeps_invalid_phases_from_initializing_any_test_input(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('An invalid phase must not prepare test input')

    monkeypatch.setattr(public, 'prepare', forbidden)
    import asyncio
    with pytest.raises(ValueError, match='known independent phase'):
        asyncio.run(public.run('hotpotqa', 'fixture-invalid-phase'))


def test_course_inputs_preserve_pdf_identity_physical_page_and_original_ocr_line_mapping():
    documents, sources = study.prepared_inputs(fixture_corpus())
    source = next(iter(sources.values()))
    assert len(documents) == len(sources) == 1
    assert source['origin_id'] == 'fixture-pdf' and source['physical_page'] == 3
    assert source['original_ocr_line_numbers'] == [0, 7]
    assert 'reference_answer' not in json.dumps(documents) and source['text'].startswith('[FIXTURE] lecture')


def test_citation_scoring_resolves_cleaned_line_indices_back_to_real_ocr_lines():
    _, sources = study.prepared_inputs(fixture_corpus())
    evidence = [{'id': 'S0:1', 'text': fixture_corpus()[0]['sentences'][1]}]
    result = analysis.citation_scores({'answer': '[FIXTURE]', 'citations': ['S0:1']}, evidence, fixture_reference(), sources)
    assert result['silver_support_f1'] == 1 and result['silver_support_recall'] == 1
    assert result['cited_original_page_line_pairs'] == [['fixture-course-p3', 7]]


def test_point_coverage_requires_both_critics_and_retains_disagreement():
    grades = fixture_grades()
    grades['direct']['covered_point_ids'] = ['p0']
    score = analysis.rubric_scores({'answer': '[FIXTURE]', 'citations': []}, fixture_reference(), grades)
    assert score['agreed_necessary_point_recall'] == .5 and score['critic_point_disagreement'] == 1
    grades['adversarial'] = None
    assert analysis.rubric_scores({'answer': '[FIXTURE]', 'citations': []}, fixture_reference(), grades)['agreed_necessary_point_recall'] == 0


def test_strict_scope_refusal_does_not_accept_a_substitute_page_citation():
    reference = fixture_reference(True)
    assert analysis.rubric_scores({'answer': '[FIXTURE] unavailable', 'citations': []}, reference, fixture_grades())['rubric_scope_refusal_correct'] == 1
    bad = analysis.rubric_scores({'answer': '[FIXTURE] unavailable', 'citations': ['S0:1']}, reference, fixture_grades())
    assert bad['rubric_scope_refusal_correct'] == 0


def test_grader_payload_is_method_blind_and_rejects_a_false_absence_label():
    _, sources = study.prepared_inputs(fixture_corpus())
    answer = {'method': 'candidate', 'selection': {'fixture': True}, 'parsed': {'answer': '[FIXTURE]', 'citations': []},
              'payload': {'evidence': []}}
    payload = grade.grade_payload({'question': '[FIXTURE] request?'}, answer, fixture_reference(True), sources)
    assert 'method' not in payload and 'selection' not in payload and 'candidate' not in json.dumps(payload)
    bad = copy.deepcopy(fixture_reference(True))
    bad['source_ids'] = ['fixture-course-p3']
    with pytest.raises(ValueError, match='actually has its requested page indexed'):
        grade.grade_payload({'question': '[FIXTURE] request?'}, answer, bad, sources)


def test_refusal_results_never_enter_the_ordinary_silver_score_denominator():
    def score(points, refusal):
        return {'answer_failed': False, 'grading_complete': True, 'agreed_necessary_point_recall': points,
                'silver_support_f1': points, 'agreed_source_faithful': 1., 'rubric_scope_refusal_correct': refusal}

    records = [{'expected_refusal': False, 'scores': {'fixture-method': score(.5, None)}},
               {'expected_refusal': False, 'scores': {'fixture-method': score(1., None)}},
               {'expected_refusal': True, 'scores': {'fixture-method': score(None, 1.)}}]
    result = analysis.aggregate(records, ['fixture-method'])['fixture-method']
    assert result['silver_point_recall_completed'] == .75 and result['answerable_planned'] == 2
    assert result['scope_refusal_planned'] == 1 and result['scope_refusal_correct_completed'] == 1
    assert not result['ordinary_accuracy_denominator_includes_refusals']
