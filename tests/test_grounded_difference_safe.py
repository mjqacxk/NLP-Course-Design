from research.grounded_difference_safe import correct, scalar_answer


def test_million_units_are_preserved():
    evidence = [{'id': 'P1', 'text': 'Membership was 6.3 million in 1947 and 1.535 million in 1929.'}]
    parsed = {'calculation': '6.3 - 1.535 = 4.765 million', 'answer': '4765000'}
    assert correct('How many more members?', evidence, parsed)['answer'] == '4765000'
    assert scalar_answer('The answer is 4.765 million.') == '4765000'
    evidence = [{'id': 'P1', 'text': 'The budgets were US$69.3 billion and US$83.7 billion.'}]
    parsed = {'calculation': '83.7 - 69.3 = 14.4 billion', 'answer': '14.4'}
    assert correct('How many fewer US dollars?', evidence, parsed)['answer'] == '14.4'


def test_partly_ungrounded_chains_preserve_the_normalized_final_answer():
    evidence = [{'id': 'P1', 'text': 'The dates mentioned are 1683, 1593 and 1606.'}]
    parsed = {'calculation': '1699 - 1683 = 16; 1606 - 1593 = 13; 16 - 13 = 3', 'answer': '3'}
    result = correct('How many more years?', evidence, parsed)
    assert result['state'] == 'unbound_step' and result['answer'] == '3'


def test_shared_format_control_is_distinct_from_computation():
    assert scalar_answer('The answer is 36 years.') == '36'
    evidence = [{'id': 'P1', 'text': 'Rates were 9.8% and 7.5%.'}]
    parsed = {'calculation': '9.8% - 7.5% = 2.3%; 2.3/7.5*100 = 30.67%', 'answer': '30.67'}
    assert scalar_answer(parsed['answer']) == '30.67'
    assert correct('How many more percent?', evidence, parsed)['answer'] == '2.3'


def test_explicit_question_units_apply_to_original_chinese_costs():
    evidence = [{'id': 'P1', 'text': '估算约557万美元。'}, {'id': 'P2', 'text': '约460万美元。'}]
    parsed = {'calculation': '557 - 460 = 97', 'answer': '100'}
    assert correct('多多少万美元？', evidence, parsed)['answer'] == '97'


def test_range_endpoints_share_a_trailing_magnitude():
    evidence = [{'id': 'P1', 'text': 'Estimates ranged from 2.3 to 17.6 million.'}]
    parsed = {'calculation': '17.6 - 2.3 = 15.3 million', 'answer': '15.3'}
    assert correct('How many millions is the difference?', evidence, parsed)['answer'] == '15.3'


def test_embedded_subtraction_does_not_replace_a_compound_result():
    evidence = [{'id': 'P1', 'text': 'The relevant distances are 46, 23 and 54 yards.'}]
    parsed = {'calculation': '46 + 23 - 54 = 15', 'answer': '15'}
    assert correct('How many more yards?', evidence, parsed)['answer'] == '15'
    assert correct('How many more yards?', evidence, parsed)['state'] == 'compound_expression'
    parsed = {'calculation': '(23 - 54) + 46 = 15', 'answer': '15'}
    assert correct('How many more yards?', evidence, parsed)['answer'] == '15'
