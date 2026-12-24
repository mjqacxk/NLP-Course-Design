from pathlib import Path

from research.live_pilot_analysis import cluster_difference, usage


def test_paired_differences_cluster_shared_pages_and_keep_missing_pairs():
    questions = [{'id': 'q1', 'gold_evidence': [{'document_id': 'doc', 'page': 1}]},
                 {'id': 'q2', 'gold_evidence': [{'document_id': 'doc', 'page': 2}]},
                 {'id': 'q3', 'gold_evidence': [{'document_id': 'doc', 'page': 9}]}]
    rows = [{'question_id': ident, 'method': method, 'metrics': {'draft_page_coverage': value}}
            for ident, method, value in [('q1', 'hyde_anchor', 1), ('q1', 'hyde', 0),
                                         ('q2', 'hyde_anchor', 1), ('q2', 'hyde', 1)]]
    result = cluster_difference(questions, rows, draws=100)
    assert result['planned_pairs'] == 3 and result['completed_pairs'] == 2
    assert result['mean_difference'] == 0.5 and result['cluster_bootstrap_ci95'] == [0, 1]
    assert result['wins'] == 1 and result['ties'] == 1 and not result['algorithm_improvement_confirmed']
    questions[1]['gold_evidence'] = questions[0]['gold_evidence']
    dependent = cluster_difference(questions, rows)
    assert dependent['clusters'] == 1 and dependent['cluster_bootstrap_ci95'] is None


def test_provider_usage_reconciles_cache_and_offpeak_without_an_invoice(tmp_path):
    path = tmp_path / 'response.json'
    path.write_text('[fixture response record]', encoding='utf-8')
    record = {'status_code': 200, 'started_at': '2026-11-05T14:00:00+00:00', 'error': 'DecodingError',
              'request_json': {'model': 'deepseek-flash'}, 'response_json': {'model': 'deepseek-flash',
              'usage': {'prompt_tokens': 100, 'completion_tokens': 10, 'prompt_cache_hit_tokens': 40, 'prompt_cache_miss_tokens': 60}}}
    result = usage([(path, record)])
    assert result['llm']['requests'] == 1 and result['llm']['input_tokens'] == 100
    assert abs(result['llm']['estimated_peak_upper_usd'] - .00003024) < 1e-12
    assert result['llm']['estimated_time_rate_usd'] == result['llm']['estimated_peak_upper_usd'] / 2
    assert result['transport_error_records'] == ['response.json'] and result['invoice_obtained'] is False


def test_unsuccessful_raw_responses_do_not_silently_become_free_usage():
    result = usage([(Path('fixture-failure.json'), {'status_code': 502, 'response_json': 'fixture upstream error'})])
    assert result['unresolved_response_records'] == ['fixture-failure.json']
    assert result['llm']['requests'] == 0 and result['raw_records'] == 1
