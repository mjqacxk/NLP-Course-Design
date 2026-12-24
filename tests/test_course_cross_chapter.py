from research.course_cross_chapter import reserve_facets, score


def test_facet_reservation_reorders_shared_pool_without_repeating_a_page():
    flat = ['a', 'b', 'c', 'd']
    assert reserve_facets(flat, [['c', 'a'], ['c', 'd']]) == ['c', 'd', 'a', 'b']
    assert reserve_facets(flat, [['outside'], ['outside']]) == flat


def test_complete_answer_with_wrong_second_citation_is_not_grounded():
    case = {'points': [
        {'requires': [['编码器']], 'sources': [{'chunk_id': 'first'}]},
        {'requires': [['Viterbi', '维特比']], 'sources': [{'chunk_id': 'second'}]},
    ]}
    evidence = [{'chunk_id': 'first'}, {'chunk_id': 'second'}]
    parsed = {'p1': {'answer': '编码器', 'citations': ['C1']},
              'p2': {'answer': '维特比算法', 'citations': ['C1']}}
    metrics = score(case, evidence, parsed)
    assert metrics['complete_answer'] and metrics['complete_retrieval']
    assert not metrics['complete_grounded']
    assert not metrics['points'][1]['support_cited']
