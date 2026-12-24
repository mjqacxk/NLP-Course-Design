import pytest

from backend.course_rule_lab import Exercise, compute
from research.course_bridge_rules import solve
from research.course_line_reader import bind


def test_arbitrary_operands_follow_two_rules_instead_of_sample_answer():
    rules = {'bpe': {'text': 'BPE'}, 'huffman': {'text': 'Huffman'}}
    result = compute(Exercise(kind='bpe_huffman', pairs={'xy': 13, 'yz': 4}, weights=[2, 8]), rules)
    assert result['intermediate'] == {'selected_pair': 'xy', 'count': 13}
    assert result['final'] == '10' and result['model_requests'] == 0


def test_missing_or_changed_rule_withholds_final_and_keeps_available_step():
    expected = {'char': {'text': 'next character'}, 'onehot': {'text': 'unique vocabulary position'}}
    operands = {'sequence': 'pqrs', 'segment': 'pq', 'vocabulary': 'srqp'}
    result = solve(('char', 'onehot'), operands, expected, {'char': expected['char']})
    assert result['intermediate'] == {'next_character': 'r'}
    assert result['final'] == '' and result['missing'] == ['onehot']
    result = solve(('char', 'onehot'), operands, expected,
                   {**expected, 'onehot': {'text': 'changed rule'}})
    assert result['final'] == ''


def test_ambiguous_frequency_and_ambiguous_segment_are_rejected():
    rules = {'bpe': {'text': 'BPE'}, 'bigram': {'text': 'bigram'}}
    with pytest.raises(ValueError, match='tie'):
        compute(Exercise(kind='bpe_bigram', pairs={'ab': 4, 'bc': 4}, prefix='abc'), rules)
    rules = {'char': {'text': 'next character'}, 'onehot': {'text': 'vocabulary'}}
    with pytest.raises(ValueError, match='unique next'):
        compute(Exercise(kind='char_onehot', sequence='ababc', segment='ab', vocabulary='abc'), rules)


def test_line_binding_rejects_out_of_bounds_and_returns_exact_source():
    lines = {'E1': ['BPE combines the most frequent pair.', 'Repeat until vocabulary is large enough.']}
    part = {'statement': 'The most frequent pair is merged.', 'source': 'E1', 'start': 1, 'end': 1}
    assert bind(part, lines)['quote'] == lines['E1'][0]
    assert bind({**part, 'end': 3}, lines) is None
