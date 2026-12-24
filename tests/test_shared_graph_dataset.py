import pytest

from research.shared_graph_dataset import NearQuestions, select_rows


def row(ident, title, kind='comparison', question=None):
    return {'id': ident, 'type': kind, 'level': 'hard', 'question': question or ('What is the date for ' + title + '?'),
            'context': {'title': [title], 'sentences': [[title + ' is a documented subject.']]},
            'supporting_facts': {'title': [title], 'sent_id': [0]}, 'answer': '2020'}


def test_new_shared_cohort_excludes_every_historical_candidate_source_and_keeps_gold_separate():
    prior = [row('old', 'Earlier subject')]
    inputs = [row('bad', 'Earlier subject', question='Where was Earlier subject based?'), row('new1', 'Unrelated planet'),
              row('new2', 'Different historian', 'bridge', 'Who is the author of Different historian?')]
    selected, excluded, audit = select_rows(inputs, prior, per_type=1)
    assert {r['id'] for r in selected} == {'new1', 'new2'}
    assert excluded == [{'id': 'bad', 'reason': 'previous_candidate_title'}]
    assert audit['prior_candidate_titles'] == 1
    with pytest.raises(ValueError, match='no silent quota reduction'):
        select_rows(inputs, prior, per_type=2)


def test_question_near_duplicate_filter_catches_minor_suffix_change():
    index = NearQuestions()
    index.add('Which scientist first developed the complete theory of this unusual effect in Europe?')
    assert index.matches('Which scientist first developed the complete theory of this unusual effect in Europe today?')
    assert not index.matches('Where did the composer of this symphony live?')
