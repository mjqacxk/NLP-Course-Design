from research.grounded_difference_locale import correct, normalize_percentages


def test_decimal_comma_percentages_preserve_original_source_offsets():
    evidence = [{'id': 'P1', 'text': 'GDP decreased by 4,5% and by 7,8%.'}]
    parsed = {'calculation': '7,8% - 4,5% = 3,3%', 'answer': '3.3'}
    result = correct('How many more percentage points?', evidence, parsed)
    assert result['answer'] == '3.3'
    assert result['decimal_comma_normalized']
    for possibilities in result['bindings']:
        for source in possibilities:
            assert evidence[0]['text'][source['start']:source['end']] == source['literal']
    assert normalize_percentages('1,234% and 7, 8%') == '1,234% and 7, 8%'
