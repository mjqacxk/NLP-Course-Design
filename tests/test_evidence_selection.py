import json

import pytest

from research.evidence_selector import hotpot_rankings, mentions, normalize, select, title_groups
from research.evidence_selection_study import comparison, evaluate, normalized


def test_alias_matching_accepts_chinese_boundaries_but_not_different_concepts():
    assert mentions('比较HMM与CRF的区别', 'HMM')
    assert mentions('GPT-1 architecture', 'GPT 1')
    assert not mentions('HHMM model', 'HMM')
    assert normalize('LSTM编码器-解码器') != normalize('LSTM')


def test_provenance_completion_reserves_unretrieved_alias_sources_with_explicit_ranking():
    groups = [{'id': 'hmm', 'aliases': ['HMM', '隐马尔可夫模型'], 'sources': ['hmm52', 'hmm58']},
              {'id': 'crf', 'aliases': ['CRF'], 'sources': ['crf86']}]
    baseline = ['crf86', 'unrelated']
    selected, trace = select('比较HMM与CRF', baseline, groups, relevance=['crf86', 'hmm52', 'hmm58', 'unrelated'], limit=2)
    assert selected == ['crf86', 'hmm52'] and not trace['labels_used']
    assert select('unmentioned concepts', baseline, groups, limit=2)[0] == baseline
    assert 'hmm52' not in select('HMM', baseline, groups, limit=2)[0]


def test_title_alias_collision_is_not_treated_as_entity_identity():
    docs = [{'id': 'A', 'title': 'Jordan (country)'}, {'id': 'B', 'title': 'Jordan (name)'}]
    groups = title_groups(docs)
    assert all('jordan' not in group['aliases'] for group in groups)


def test_bridge_selector_uses_context_link_without_reading_gold_or_answer():
    docs = [{'id': 'a', 'title': 'Alpha person', 'text': 'Alpha person was born in Beta city.'},
            {'id': 'b', 'title': 'Beta city', 'text': 'Beta city is a city in country Z.'},
            {'id': 'c', 'title': 'Distractor', 'text': 'Alpha person country country country.'}]
    rankings, trace = hotpot_rankings('In which country was Alpha person born?', docs)
    assert rankings['facet_bridge'] == ['a', 'b']
    assert any(choice['reason'] == 'one_hop_title_link' for choice in trace['choices'])


def fixture_row(ident='fixture'):
    return {'id': ident, 'question': 'In which country was Alpha person born?', 'type': 'bridge', 'level': 'easy',
            'context': {'title': ['Alpha person', 'Beta city', 'Distractor'],
                        'sentences': [['Alpha person was born in Beta city.'], ['Beta city is in Z.'], ['Other country.']]},
            'supporting_facts': {'title': ['Alpha person', 'Beta city'], 'sent_id': [0, 0]}}


def test_human_evidence_locators_and_replay_are_validated(tmp_path):
    row = normalized(fixture_row())
    summary, rows = evaluate([row], tmp_path)
    assert summary['n'] == 1 and rows[0]['metrics']['facet_bridge']['joint_supporting_paragraph_hit_at_2'] == 1
    assert evaluate([row], tmp_path)[0] == summary
    path = tmp_path / 'raw.jsonl'
    path.write_text('{}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='changed'):
        evaluate([row], tmp_path)
    bad = fixture_row()
    bad['supporting_facts']['sent_id'][0] = 99
    with pytest.raises(ValueError, match='locator'):
        normalized(bad)


def test_primary_statistics_cluster_shared_human_sources_and_keep_negative_results(tmp_path):
    _, rows = evaluate([normalized(fixture_row('a')), normalized(fixture_row('b'))], tmp_path)
    value = comparison(rows, 'facet_bridge', 'exact_title', {'draws': 100, 'seed': 1})
    assert value['n'] == 2 and value['clusters'] == 1 and value['cluster_ci95'] is None
    assert value['wins'] + value['ties'] + value['losses'] == 2
    assert json.loads((tmp_path / 'summary.json').read_text('utf-8'))['n'] == 2
