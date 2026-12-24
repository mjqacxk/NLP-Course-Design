import copy

import pytest

from research import course_source_quality as quality


def fixture_source():
    lines = ['[FIXTURE] A prose heading', '[FIXTURE] This line states an original supported fact.',
             '[FIXTURE] Diagram labels with no encoded relation.', '[FIXTURE] Another readable statement.', 'Page 99']
    return {'id': 'fixture-source', 'document_id': 'fixture-doc', 'physical_page': 3,
            'text': '\n'.join(lines), 'sentences': lines}


def fixture_review():
    return {'source_id': 'fixture-source', 'physical_page': 3, 'layout_kind': 'mixed_needs_line_mask',
            'allowed_original_line_ranges': [[0, 1], [3, 4]]}


def test_visual_mask_retains_original_line_mapping_and_does_not_promote_the_visible_slide_label_to_physical_page():
    source = fixture_source()
    original = copy.deepcopy(source)
    projected = quality.masked_source(source, fixture_review())
    assert projected['original_ocr_line_numbers'] == [0, 1, 3]
    assert projected['physical_page'] == 3 and 'Diagram labels' not in projected['text']
    assert 'Page 99' not in projected['text'] and projected['original_ocr_sentences'][-1] == 'Page 99'
    assert source == original


@pytest.mark.parametrize('ranges', [None, [[0, 2], [2, 3]], [[0, 50]]])
def test_missing_overlapping_or_out_of_page_masks_are_rejected(ranges):
    review = fixture_review()
    review['allowed_original_line_ranges'] = ranges
    with pytest.raises(ValueError):
        quality.masked_source(fixture_source(), review)


def test_a_transcription_keeps_raw_ocr_and_requires_a_recorded_image_check():
    source, review = fixture_source(), fixture_review()
    review['transcription_corrections'] = [{'original_line': 1, 'raw_ocr': source['sentences'][1],
        'transcription': '[FIXTURE] Precisely transcribed text.', 'verified_against_original_image': True}]
    projected = quality.masked_source(source, review)
    assert projected['sentences'][1] == '[FIXTURE] Precisely transcribed text.'
    assert projected['original_ocr_sentences'][1] == source['sentences'][1]
    review['transcription_corrections'][0]['verified_against_original_image'] = False
    with pytest.raises(ValueError, match='exact original OCR and inspected page'):
        quality.masked_source(source, review)


@pytest.mark.parametrize('kind', ['cover', 'image_or_formula', 'table_or_layout', 'code_or_ui_screenshot'])
def test_nontextual_layouts_are_not_turned_into_textual_evidence(kind):
    review = fixture_review()
    review['layout_kind'] = kind
    assert quality.masked_source(fixture_source(), review) is None


def test_slide_copies_match_even_when_the_parent_lecture_and_visible_page_footer_differ():
    text = ('[FIXTURE] A sufficiently long original lecture paragraph about different language-model assumptions. ' * 3)
    assert quality.repeated(text + '\nPage 5', text + '\nPage 117')
    assert not quality.repeated(text, '[FIXTURE] A distinct subject explains a different sequence-learning mechanism and inference procedure.')
