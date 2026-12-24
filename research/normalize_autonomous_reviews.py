"""Normalize explicit rubric point numbers in saved local critiques, without re-judging."""

import argparse
import copy
import re
from pathlib import Path

from backend.config import ROOT
from research.autonomous_dataset import read, validate
from research.hotpot_model_pilot import now, write_json
from research.paper_protocol import content_hash
from research.public_benchmark import sha256


def point_ids(values, allowed):
    result = []
    for value in values:
        if isinstance(value, str) and value in allowed:
            result.append(value)
        elif (type(value) is int and value > 0 or isinstance(value, str) and re.fullmatch(r'[1-9]\d*', value)) and 'p' + str(value) in allowed:
            result.append('p' + str(value))
        else:
            return None
    return result


def normalize(row):
    result = copy.deepcopy(row)
    allowed = {point['id'] for point in row['scoring_points']}
    for judge in result['judges']:
        judge['normalized_supported_points'] = point_ids(judge['supported_points'], allowed)
    approved = not row['issues'] and bool(allowed) and len(row['judges']) == 2 and all(
        judge['verdict'] == 'approve' and judge['normalized_supported_points'] is not None
        and allowed <= set(judge['normalized_supported_points']) and not judge['ambiguities'] for judge in result['judges'])
    result['review_status'] = 'autonomous_approved' if approved else 'autonomous_revision_required'
    result['format_normalization'] = {'kind': 'explicit_integer_rubric_ID_to_existing_pN_only',
                                      'original_status': row['review_status'], 'judge_verdicts_changed': False,
                                      'answers_changed': False, 'new_model_calls': 0}
    return result


def run(root, folder):
    validate(root, folder)
    outcomes = []
    for path in sorted((folder / 'course_review').glob('*.json')):
        row = normalize(read(path))
        row['original_review_sha256'] = sha256(path)
        write_json(folder / 'course_review_normalized' / path.name, row)
        outcomes.append(row)
    approved = [row for row in outcomes if row['review_status'] == 'autonomous_approved']
    frozen = {'protocol_id': folder.name, 'reference_quality': 'autonomous_silver', 'split': 'development',
              'items': approved, 'human_gold': False, 'reviewer_kind': 'autonomous',
              'derivation': 'saved same-model dual critiques with deterministic explicit rubric-ID normalization'}
    version = content_hash(frozen)
    write_json(folder / 'course_datasets' / (version + '.json'), frozen)
    old_summary = folder / 'course_review_summary.json'
    if not (folder / 'course_review_original_summary.json').exists():
        write_json(folder / 'course_review_original_summary.json', read(old_summary))
    summary = {**read(old_summary), 'checked_at': now(), 'autonomous_approved': len(approved),
               'revision_required': len(outcomes) - len(approved), 'dataset_version': version,
               'format_normalization_only': True, 'new_model_requests': 0,
               'questions': [{key: row[key] for key in ('id', 'question', 'review_status', 'issues')} for row in outcomes]}
    write_json(old_summary, summary)
    write_json(Path(root) / 'research/local_study/course_review_status.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
        parser.error('Exact local study ID required')
    print(run(ROOT, ROOT / 'data/local_research' / args.id))


if __name__ == '__main__':
    main()
