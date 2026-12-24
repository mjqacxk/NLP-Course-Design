from research.grounded_difference import correct


def test_grounded_difference_corrects_unrequested_relative_percentage():
    evidence = [{'id': 'P1', 'text': 'The rate is 75.3 for males and 63.5 for females.'}]
    parsed = {'calculation': '75.3 - 63.5 = 11.8; then 11.8 / 63.5 * 100 = 18.58%', 'answer': '18.58'}
    result = correct('How many more percent males than females?', evidence, parsed)
    assert result['answer'] == '11.8'
    assert result['state'] == 'source_bound_difference'
    for matches in result['bindings']:
        assert matches and matches[0]['source'] == 'P1'


def test_unbound_or_conflicting_calculations_preserve_the_original_answer():
    evidence = [{'id': 'P1', 'text': 'A has 20 and B has 12.'}]
    assert correct('How many more?', evidence, {'calculation': '99 - 12 = 87', 'answer': '87'})['state'] == 'original'
    assert correct('How many more?', evidence, {
        'calculation': '20 - 12 = 8; 20 - 20 = 0', 'answer': '8'})['state'] == 'original'
    assert correct('How many more?', evidence, {
        'calculation': '20 - 12 = 8', 'answer': '7'})['answer'] == '8'
    assert correct('How many more?', evidence, {
        'calculation': '20 - 12', 'answer': '7'})['answer'] == '8'


def test_age_ranges_and_non_difference_questions_do_not_trigger_correction():
    evidence = [{'id': 'P1', 'text': 'Ages 15-64 account for 68.12%, and older people for 20.68%.'}]
    parsed = {'calculation': 'Ages 15-64: 68.12% - 20.68% = 47.44%', 'answer': '47.44'}
    assert correct('How many more people?', evidence, parsed)['answer'] == '47.44'
    assert correct('What is their ratio?', evidence, parsed)['state'] == 'original'
