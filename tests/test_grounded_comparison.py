import pytest

from research.grounded_comparison import compare, intent


def evidence(a='Alice (born 12 May 1948) is a musician.', b='Bob (born May 29, 1978) is a singer.'):
    return [{'id': 'S0:0', 'title': 'Alice', 'sentence_index': 0, 'text': a},
            {'id': 'S1:0', 'title': 'Bob', 'sentence_index': 0, 'text': b}]


def test_comparison_uses_two_original_date_spans_and_exact_operation():
    rows = evidence()
    result = compare('Who is younger, Alice or Bob?', rows)
    assert result['applied'] and result['answer'] == 'Bob' and result['citations'] == ['S0:0', 'S1:0']
    assert result['proof']['labels_accessed'] is False
    for operand in result['proof']['operands']:
        row = next(row for row in rows if row['id'] == operand['source_id'])
        assert row['text'][slice(*operand['span'])] == operand['quote']
    assert compare('Who was born first, Alice or Bob?', rows)['answer'] == 'Alice'


def test_film_years_require_film_context_and_explicit_release_comparison():
    rows = evidence('Alice is a 2006 documentary film.', 'Bob is a 2003 documentary film.')
    assert compare('Which documentary was made first, Alice or Bob?', rows)['answer'] == 'Bob'
    assert not compare('Are Alice and Bob of the same nationality?', rows)['applied']
    assert not compare('Who was born first, Alice or Bob?', rows)['applied']


@pytest.mark.parametrize('question', ['Which person was not born first, Alice or Bob?', 'Who lived longer, Alice or Bob?',
                                      'Who was born first, Alice or Charlie?', 'Are Alice and Bob American?'])
def test_unsupported_conditions_do_not_override_model_answer(question):
    assert not compare(question, evidence())['applied']


def test_date_precision_ties_invalid_dates_and_other_subjects_are_not_used():
    assert not compare('Who is younger, Alice or Bob?', evidence('Alice (born 1948) is a singer.', 'Bob (born 12 May 1948) is a singer.'))['applied']
    assert not compare('Who is younger, Alice or Bob?', evidence('Alice (born 31 February 1948) is a singer.'))['applied']
    rows = evidence()
    rows[0]['sentence_index'] = 1
    assert not compare('Who is younger, Alice or Bob?', rows)['applied']


def test_deceased_birth_date_is_not_confused_with_death_date():
    rows = evidence('Alice (December 4, 1960 – March 23, 2014) was a singer.', 'Bob (born 1983) is a musician.')
    assert compare('Who was born first, Alice or Bob?', rows)['answer'] == 'Alice'
    assert intent('Who was born first, Alice or Bob?') == ('birth_date', 'min')
