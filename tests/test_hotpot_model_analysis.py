from research.hotpot_model_analysis import paired, raw_json_answer, stage


def test_partial_primary_keeps_planned_denominator_and_negative_pairs():
    questions = [{'id': 'a', 'type': 'bridge'}, {'id': 'b', 'type': 'bridge'}, {'id': 'c', 'type': 'comparison'}]
    references = {q['id']: {'gold_documents': [q['id']]} for q in questions}
    rows = [{'question_id': 'a', 'method': 'candidate', 'answer_em': 0}, {'question_id': 'a', 'method': 'baseline', 'answer_em': 1}]
    result = paired(rows, questions, references, 'candidate', 'baseline', subset='bridge')
    assert result['planned_pairs'] == 2 and result['complete_pairs'] == 1
    assert result['mean_difference'] == -1 and result['losses'] == 1 and result['cluster_ci95'] is None
    all_result = paired(rows, questions, references, 'candidate', 'baseline', subset='all')
    assert all_result['planned_pairs'] == 3 and all_result['complete_pairs'] == 1


def test_citation_independent_metric_and_summary_request_classification():
    assert raw_json_answer('{"answer":"yes","citations":["unknown"]}') == 'yes'
    assert raw_json_answer('not-json') == ''
    assert stage({'request_json': {'messages': [{'role': 'user', 'content': 'synthesize a list of descriptions'}]}}) == 'entity_relation_summary'
    assert stage({'request_json': {'messages': [{'role': 'system', 'content': 'Use entity<|#|> and end <|COMPLETE|>'}]}}) == 'entity_relation_extraction'
