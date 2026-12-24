from research.normalize_autonomous_reviews import normalize, point_ids


def test_numbered_point_ids_map_only_to_existing_unambiguous_rubric_ids():
    assert point_ids([1, '2', 'p3'], {'p1', 'p2', 'p3'}) == ['p1', 'p2', 'p3']
    for value in ([True], ['criterion 1'], [4], ['0'], [['p1']]):
        assert point_ids(value, {'p1'}) is None


def fixture():
    return {'scoring_points': [{'id': 'p1'}], 'issues': [], 'review_status': 'autonomous_revision_required',
            'judges': [{'verdict': 'approve', 'supported_points': [1], 'ambiguities': []},
                       {'verdict': 'approve', 'supported_points': ['p1'], 'ambiguities': []}]}


def test_normalization_preserves_original_critiques_and_records_format_repair():
    row = fixture()
    result = normalize(row)
    assert result['review_status'] == 'autonomous_approved'
    assert result['judges'][0]['supported_points'] == row['judges'][0]['supported_points'] == [1]
    assert result['format_normalization']['judge_verdicts_changed'] is False
    assert 'normalized_supported_points' not in row['judges'][0]


def test_source_or_critique_failures_cannot_become_approved_by_normalization():
    row = fixture()
    row['issues'] = ['image_not_verified_by_text_model']
    assert normalize(row)['review_status'] == 'autonomous_revision_required'
    row['issues'] = []
    row['judges'][1]['verdict'] = 'revise'
    assert normalize(row)['review_status'] == 'autonomous_revision_required'
