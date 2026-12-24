from research.grounded_arithmetic import execute, quantities


def test_quantities_preserve_original_offsets_and_written_numbers():
    evidence = [{'id': 'P1', 'text': 'A gained 1,200 yards; B gained twenty-seven yards. 费用557万美元。'}]
    rows = quantities(evidence)
    assert [row['value'] for row in rows] == ['1200', '27', '557']
    for row in rows:
        assert evidence[0]['text'][row['start']:row['end']] == row['literal']
    assert [row['unit'] for row in rows] == ['yard', 'yard', '万美元']


def test_execution_uses_original_numbers_and_checks_units():
    evidence = [{'id': 'P1', 'text': 'A gained 28 yards. B gained 13 yards. C scored 3 points.'}]
    result = execute({'operation': 'absolute_difference', 'operands': ['N1', 'N2']}, evidence)
    assert result['answer'] == '15' and result['citations'] == ['P1']
    assert execute({'operation': 'subtract', 'operands': ['N1', 'N3']}, evidence)['state'] == 'incompatible_units'
    assert execute({'operation': 'subtract', 'operands': ['N1', 'N999']}, evidence)['state'] == 'invalid_operand'


def test_zero_division_and_duplicated_count_do_not_produce_answers():
    evidence = [{'id': 'P1', 'text': 'A has 5 and B has 0.'}]
    assert execute({'operation': 'divide', 'operands': ['N1', 'N2']}, evidence)['answer'] == ''
    assert execute({'operation': 'count', 'operands': ['N1', 'N1']}, evidence)['state'] == 'duplicate_count'
