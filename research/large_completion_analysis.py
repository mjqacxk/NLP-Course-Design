"""Post-run accounting and simple-control analysis; does not call models."""

import argparse
import json
import statistics
from collections import Counter

from backend.config import ROOT
from research.chronology_study import read
from research.hotpot_model_pilot import now, write_json
from research.large_local_study import pair_stats, validate


def run(root, folder):
    validate(root, folder)
    summary = read(folder / 'summary.json')
    if not all(group['complete'] for group in summary['cohorts'].values()):
        raise ValueError('Complete both cohorts before final accounting')
    questions, refs = read(folder / 'questions.json'), read(folder / 'references.json')
    primary = [read(path) for path in (folder / 'primary/results').glob('*.json')]
    controls = {
        'scope': 'Prespecified simple control, secondary analysis; no method retuning',
        'contextual_minus_exact_answer': pair_stats(primary, questions, refs, 'contextual_pairs', 'exact_priority'),
        'exact_minus_strong_answer': pair_stats(primary, questions, refs, 'exact_priority', 'strong_reader'),
        'contextual_minus_exact_support': pair_stats(primary, questions, refs, 'contextual_pairs', 'exact_priority', metric='support_f1'),
        'contextual_minus_exact_joint': pair_stats(primary, questions, refs, 'contextual_pairs', 'exact_priority', metric='joint_f1'),
    }
    write_json(folder / 'simple_control_analysis.json', controls)
    write_json(root / 'research/large_study/simple_control_analysis.json', controls)
    usage, formatting = {}, {}
    for cohort in ('primary', 'secondary', 'diagnostics', 'course'):
        requests = [read(path) for path in (folder / 'inference' / cohort).glob('**/requests/*.json')]
        seconds = [row['elapsed_s'] for row in requests if 'elapsed_s' in row]
        usage[cohort] = {
            'requests': len(requests),
            'responses': sum('response_json' in row for row in requests),
            'prompt_tokens': sum(row.get('response_json', {}).get('usage', {}).get('prompt_tokens', 0) for row in requests),
            'completion_tokens': sum(row.get('response_json', {}).get('usage', {}).get('completion_tokens', 0) for row in requests),
            'observed_elapsed_s': sum(seconds),
            'median_request_s': statistics.median(seconds) if seconds else None,
            'max_request_s': max(seconds) if seconds else None,
            'over_60s_requests_preserved': sum(value > 60 for value in seconds),
            'finish_reasons': dict(Counter(choice.get('finish_reason') for row in requests for choice in row.get('response_json', {}).get('choices', []))),
            'cloud_requests': sum(row.get('paid_api') is not False for row in requests),
        }
        rows = [read(path) for path in (folder / cohort / 'results').glob('*.json')]
        if cohort in ('primary', 'secondary'):
            formatting[cohort] = {}
            for method in sorted({row['method'] for row in rows}):
                subset = [row for row in rows if row['method'] == method]
                formatting[cohort][method] = {
                    'n': len(subset), 'valid_format_and_citation_identity': sum(row.get('parsed') is not None for row in subset),
                    'errors': dict(Counter(row.get('parse_error') or row.get('error') or 'unclassified_failure'
                                          for row in subset if row.get('parsed') is None)),
                    'invalid_responses_scored_zero': True,
                }
    report = {'id': folder.name, 'checked_at': now(), 'cohorts': usage, 'formatting': formatting,
              'total_local_requests': sum(row['requests'] for row in usage.values()),
              'total_prompt_tokens': sum(row['prompt_tokens'] for row in usage.values()),
              'total_completion_tokens': sum(row['completion_tokens'] for row in usage.values()),
              'cloud_requests': sum(row['cloud_requests'] for row in usage.values()),
              'billed_cloud_cost': 0, 'electricity_cost_measured': False,
              'primary_identical_input_reuses': len(primary) - usage['primary']['requests'],
              'latency_scope': 'Observed local wall clock including host pauses; not a controlled performance benchmark',
              'new_model_requests_by_analysis': 0}
    write_json(folder / 'accounting.json', report)
    write_json(root / 'research/large_study/accounting.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if len(args.id) != 24 or any(char not in '0123456789abcdef' for char in args.id):
        parser.error('Exact larger study ID required')
    print(json.dumps(run(ROOT, ROOT / 'data/large_local_studies' / args.id), ensure_ascii=False))


if __name__ == '__main__':
    main()
