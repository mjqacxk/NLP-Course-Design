from research.grounded_difference_resume import failure_result


def test_truncated_generation_is_preserved_and_scored_as_a_shared_failure():
    receipt = {'id': 'request1', 'request_json': {'messages': [{'role': 'user', 'content': 'question'}]},
               'response_json': {'choices': [{'finish_reason': 'length',
                                              'message': {'content': '{"calculation":"unfinished'}}]}}
    row = failure_result(receipt)
    assert row['raw'] == '{"calculation":"unfinished'
    assert row['parsed'] is None
    assert row['baseline_score'] == row['corrected_score'] == row['unbound_score'] == {'em': 0., 'f1': 0.}
    assert row['failure']['request_id'] == 'request1'
