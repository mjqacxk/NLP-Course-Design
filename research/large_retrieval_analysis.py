"""Full-cohort retrieval measurement, separate from generation outcomes."""

import argparse
import json

from backend.config import ROOT
from research.chronology_study import read
from research.entity_evidence import METHODS, pack
from research.hotpot_model_pilot import now, write_json
from research.large_local_study import pair_stats, validate, verify_dataset


def run(root, folder):
    validate(root, folder)
    verify_dataset(folder)
    questions, refs = read(folder / 'questions.json'), read(folder / 'references.json')
    rows = []
    for q in questions:
        gold = {tuple(row) for row in refs[q['id']]['supporting_facts']}
        for method in METHODS:
            evidence, packing = pack(q['question'], q['documents'], method)
            provided = {(row['title'], row['sentence_index']) for row in evidence}
            rows.append({'question_id': q['id'], 'type': q['type'], 'method': method,
                         'joint_source_hit': float(set(refs[q['id']]['gold_documents']) <= set(packing['source_ids'])),
                         'support_sentence_recall': len(provided & gold) / len(gold), 'evidence': evidence, 'packing': packing})
    methods = {method: {key: sum(row[key] for row in rows if row['method'] == method) / len(questions)
                       for key in ('joint_source_hit', 'support_sentence_recall')} for method in METHODS}
    comparisons = [pair_stats(rows, questions, refs, 'contextual_pairs', baseline, metric=metric)
                   for baseline in ('facet_bridge', 'exact_priority') for metric in ('joint_source_hit', 'support_sentence_recall')]
    report = {'id': folder.name, 'checked_at': now(), 'n': len(questions), 'methods': methods, 'comparisons': comparisons,
              'new_model_requests': 0, 'generation_primary_outcome_unchanged': True, 'analysis': 'prespecified retrieval secondary outcomes'}
    write_json(folder / 'retrieval_rows.json', rows)
    write_json(folder / 'retrieval_summary.json', report)
    write_json(root / 'research/large_study/retrieval.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
        parser.error('Exact larger study ID required')
    print(json.dumps(run(ROOT, ROOT / 'data/large_local_studies' / args.id), ensure_ascii=False))


if __name__ == '__main__':
    main()
