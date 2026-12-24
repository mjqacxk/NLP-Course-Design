import copy
import json

import httpx
import pytest

from research import course_silver as silver
from research.local_reproduction_client_v2 import LocalModelSession
from research.public_benchmark import sha256
from research.reproduction_io import write_json


def fixture_sources():
    return {key: {'id': key, 'document_id': 'fixture-doc-' + key, 'document_name': '[FIXTURE] lecture ' + key,
        'physical_page': 12, 'pdf_sha256': 'fixture-pdf-sha', 'ocr_sha256': 'fixture-ocr-sha',
        'sentences': ['[FIXTURE] 这里明确给出课程概念的定义和作用。', '[FIXTURE] 这里提供原文明确支持的第二条知识。'],
        'pdf_url': '/fixture-only.pdf#page=12', 'image_url': '/fixture-only-page.png'} for key in ('a', 'b')}


def fixture_draft():
    return {'question': '[FIXTURE] 两个课程概念分别如何利用上下文？', 'reference_answer': '[FIXTURE] 两个概念分别利用对应上下文。',
            'cannot_form_question': False, 'requires_image': False, 'reason': '',
            'evidence': [{'id': 'e0', 'source_id': 'a', 'start_line': 0, 'end_line': 0},
                         {'id': 'e1', 'source_id': 'b', 'start_line': 1, 'end_line': 1}],
            'required_points': [{'id': 'p0', 'text': '[FIXTURE] 第一个必要点。', 'evidence_ids': ['e0']},
                                {'id': 'p1', 'text': '[FIXTURE] 第二个必要点。', 'evidence_ids': ['e1']}],
            'reasoning_steps': [{'text': '[FIXTURE] 第一步。', 'evidence_ids': ['e0']},
                                {'text': '[FIXTURE] 第二步。', 'evidence_ids': ['e1']}]}


def fixture_task(category='comparison'):
    return {'id': 'fixture-task', 'category': category, 'source_ids': ['a', 'b']}


def fixture_critics():
    return {key: {'parsed': {'verdict': 'approve', 'reason': '[FIXTURE] supported', 'supported_point_ids': ['p0', 'p1'],
        'ambiguities': [], 'requires_image': False, 'category_supported': True, 'genuine_reasoning_steps': 2}} for key in silver.CRITICS}


@pytest.mark.parametrize('entry', ['prepare', 'drafts', 'freeze'])
def test_new_course_labels_cannot_be_generated_before_the_selected_candidate_is_frozen(tmp_path, entry):
    write_json(tmp_path / 'research/completion/validation_study_pointer.json', {'id': 'fixture', 'folder': 'data/validation'})
    write_json(tmp_path / 'research/completion/validation_study_status.json', {'id': 'fixture', 'complete': False, 'outcomes': 0})
    with pytest.raises(ValueError, match='Complete all200 validation questions'):
        if entry == 'prepare':
            silver.prepare(tmp_path)
        elif entry == 'freeze':
            silver.freeze(tmp_path)
        else:
            silver.run(entry, root=tmp_path)
    assert not (tmp_path / 'data').exists()


def test_chinese_paraphrase_punctuation_and_fullwidth_latin_do_not_bypass_duplicate_checks():
    assert silver.similarity('自然语言处理ＮＬＰ的英文全称是什么？', '自然语言处理（NLP）的英文全称是什么') == 1
    with pytest.raises(ValueError, match='repeats a historical'):
        silver.validate_draft(fixture_draft(), fixture_task(), fixture_sources(), [fixture_draft()['question']])


def test_evidence_quotes_are_copied_from_original_lines_and_unknown_references_are_rejected():
    draft = silver.validate_draft(fixture_draft(), fixture_task(), fixture_sources(), [])
    assert draft['evidence'][0]['quote'] == fixture_sources()['a']['sentences'][0]
    assert draft['evidence'][0]['physical_page'] == 12
    forged = fixture_draft()
    forged['required_points'][0]['evidence_ids'] = ['unprovided-fixture-evidence']
    with pytest.raises(ValueError, match='lacks valid original evidence'):
        silver.validate_draft(forged, fixture_task(), fixture_sources(), [])


def test_a_draft_cannot_quote_across_a_removed_diagram_region():
    sources = fixture_sources()
    sources['a']['original_ocr_line_numbers'] = [0, 4]
    sources['a']['original_ocr_sentences'] = [sources['a']['sentences'][0], '', '', '', sources['a']['sentences'][1]]
    draft = fixture_draft()
    draft['evidence'][0].update(start_line=0, end_line=4)
    with pytest.raises(ValueError, match='line range differs'):
        silver.validate_draft(draft, fixture_task(), sources, [])
    draft['evidence'][0].update(start_line=4, end_line=4)
    valid = silver.validate_draft(draft, fixture_task(), sources, [])
    assert valid['evidence'][0]['quote'] == sources['a']['sentences'][1]
    numbered = silver.numbered_sources(fixture_task(), sources)
    assert [row['line'] for row in numbered[0]['lines']] == [0, 4]


def test_missing_point_support_or_unproven_multihop_cannot_be_auto_approved():
    draft = silver.validate_draft(fixture_draft(), fixture_task('multi_hop'), fixture_sources(), [])
    critics = fixture_critics()
    assert silver.reviewers_approve(draft, critics)
    critics['adversarial']['parsed']['genuine_reasoning_steps'] = 1
    assert not silver.reviewers_approve(draft, critics)
    critics = fixture_critics()
    critics['direct']['parsed']['supported_point_ids'] = ['p0']
    assert not silver.reviewers_approve(draft, critics)


def test_image_dependent_questions_remain_outside_textual_silver():
    value = fixture_draft()
    value['requires_image'] = True
    with pytest.raises(ValueError, match='Image/formula-dependent'):
        silver.validate_draft(value, fixture_task(), fixture_sources(), [])


def test_scope_refusal_is_based_on_absence_of_the_exact_real_page_and_uses_no_model():
    task = {'id': 'fixture-refusal', 'category': 'scope_refusal', 'source_ids': ['a']}
    result = silver.scope_refusal(task, fixture_sources(), {'b'})
    assert result['scope_absence_verified'] and result['required_points'] == []
    assert 'PDF物理第12页' in result['question'] and result['requested_source']['physical_page'] == 12
    with pytest.raises(ValueError, match='absent from the textual corpus'):
        silver.scope_refusal(task, fixture_sources(), {'a', 'b'})


def test_schema_validation_does_not_treat_integer_truthiness_as_a_review_boolean():
    value = fixture_critics()['direct']['parsed']
    silver.validate_schema(value, silver.REVIEW_SCHEMA)
    value['category_supported'] = 1
    with pytest.raises(ValueError, match='scalar type differs'):
        silver.validate_schema(value, silver.REVIEW_SCHEMA)


def test_raw_label_receipts_resume_once_and_detect_edited_parsed_labels(tmp_path):
    calls = []
    value = fixture_critics()['direct']['parsed']

    def respond(request):
        calls.append(request)
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': json.dumps(value)}}],
                                       'usage': {'prompt_tokens': 50, 'completion_tokens': 20}})

    client = LocalModelSession(tmp_path / 'inference', caps={'requests': 1, 'input_tokens': 8192, 'output_tokens': 768},
                               transport=httpx.MockTransport(respond))
    path = tmp_path / 'reviews/fixture-direct.json'
    payload = {'fixture': 'explicitly synthetic source-check input'}
    first = silver.call(client, '[FIXTURE] independent source critic', payload, silver.REVIEW_SCHEMA, 768, path)
    assert silver.call(client, '[FIXTURE] independent source critic', payload, silver.REVIEW_SCHEMA, 768, path) == first
    assert len(calls) == 1 and client.stats()['requests'] == 1
    silver.verify_call(first, tmp_path, '[FIXTURE] independent source critic', payload, silver.REVIEW_SCHEMA, 768)
    altered = copy.deepcopy(first)
    altered['parsed']['verdict'] = 'reject'
    with pytest.raises(ValueError, match='Parsed course label differs'):
        silver.verify_call(altered, tmp_path, '[FIXTURE] independent source critic', payload, silver.REVIEW_SCHEMA, 768)
    with pytest.raises(ValueError, match='different original input'):
        silver.call(client, '[FIXTURE] changed critic', payload, silver.REVIEW_SCHEMA, 768, path)


def test_malformed_approval_is_preserved_as_a_failure_not_as_silver(tmp_path):
    def respond(request):
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': '{"verdict":"approve"}'}}],
                                       'usage': {'prompt_tokens': 20, 'completion_tokens': 10}})

    client = LocalModelSession(tmp_path / 'inference', caps={'requests': 1, 'input_tokens': 8192, 'output_tokens': 768},
                               transport=httpx.MockTransport(respond))
    row = silver.call(client, '[FIXTURE] critic', {'fixture': True}, silver.REVIEW_SCHEMA, 768, tmp_path / 'review.json')
    assert row['parsed'] is None and row['raw'] == '{"verdict":"approve"}' and row['error']
    assert not silver.reviewers_approve({'required_points': [{'id': 'p0'}], 'category': 'definition'}, {'direct': row})
    silver.verify_call(row, tmp_path, '[FIXTURE] critic', {'fixture': True}, silver.REVIEW_SCHEMA, 768)


def test_approval_shortage_does_not_borrow_items_from_another_category():
    spec = {'answerable_type_quotas': dict.fromkeys(silver.TYPES, 1), 'planned_separate_scope_refusals': 2,
            'minimum_selected_course_documents': 1, 'selection_seed': 'fixture'}
    with pytest.raises(ValueError, match='fixed category quota stays unchanged'):
        silver.select_approved([], spec)


def test_frozen_label_dataset_rejects_changed_raw_review_history(tmp_path, monkeypatch):
    question, raw = tmp_path / 'questions.json', tmp_path / 'drafts/fixture.json'
    write_json(question, [{'fixture': True}])
    write_json(raw, {'fixture': 'original raw history'})
    write_json(tmp_path / 'dataset.json', {'files': {'questions.json': sha256(question)},
        'raw_generation_and_review_sha256': {'drafts/fixture.json': sha256(raw)}})
    monkeypatch.setattr(silver, 'prepare', lambda *args: (tmp_path, {}, [], {}, []))
    assert silver.freeze(tmp_path)['files']['questions.json'] == sha256(question)
    write_json(raw, {'fixture': 'edited after freezing'})
    with pytest.raises(ValueError, match='bytes changed'):
        silver.freeze(tmp_path)
