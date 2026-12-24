"""Cross-check complete study metrics with unmodified official evaluator functions."""

import argparse
import ast
import contextlib
import io
import json
import re
import string
from collections import Counter

from backend.config import ROOT
from research.chronology_study import read
from research.hotpot_model_pilot import now, write_json
from research.large_local_study import METHODS, pair_stats, validate
from research.public_benchmark import sha256
from research.verify_reader_confirmation import case_kind


def run(root, folder):
    validate(root, folder)
    source = root / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py'
    meta = read(root / 'research/hotpot_model_pilot/evaluator-source.json')
    if sha256(source) != meta['sha256']:
        raise ValueError('Official evaluator hash differs')
    tree = ast.parse(source.read_text('utf-8'))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    namespace = {'re': re, 'string': string, 'Counter': Counter, 'json': json}
    exec(compile(tree, str(source), 'exec'), namespace)
    questions, refs = read(folder / 'questions.json'), read(folder / 'references.json')
    summary = read(folder / 'summary.json')
    report = {'id': folder.name, 'checked_at': now(), 'official_evaluator_sha256': sha256(source),
              'outcomes_crosschecked': 0, 'checks': [], 'new_model_requests': 0, 'reader_cases': {}}
    for cohort in ('primary', 'secondary'):
        if not summary['cohorts'][cohort]['complete']:
            raise ValueError('Complete both prespecified cohorts before final official cross-check')
        ids = set(read(folder / 'secondary_ids.json')) if cohort == 'secondary' else {q['id'] for q in questions}
        qs = [q for q in questions if q['id'] in ids]
        methods = ('original_reader', 'strong_reader') if cohort == 'secondary' else METHODS
        all_rows = []
        for method in methods:
            predictions, gold = {'answer': {}, 'sp': {}}, []
            for q in qs:
                result = read(folder / cohort / 'results' / (q['id'] + '-' + method + '.json'))
                all_rows.append(result)
                predicted = result['parsed']
                sentences = {row['id']: [row['title'], row['sentence_index']] for row in result['evidence']}
                predictions['answer'][q['id']] = predicted['answer'] if predicted else ''
                predictions['sp'][q['id']] = [sentences[key] for key in predicted['citations']] if predicted else []
                gold.append({'_id': q['id'], 'answer': refs[q['id']]['reference_answer'], 'supporting_facts': refs[q['id']]['supporting_facts']})
            target = folder / 'official_scoring' / cohort / method
            write_json(target / 'predictions.json', predictions)
            write_json(target / 'references.json', gold)
            capture = io.StringIO()
            with contextlib.redirect_stdout(capture):
                namespace['eval'](str(target / 'predictions.json'), str(target / 'references.json'))
            metrics = ast.literal_eval(capture.getvalue().strip())
            own = summary['cohorts'][cohort]['methods'][method]
            for key, official in (('answer_em', 'em'), ('answer_f1', 'f1'), ('support_f1', 'sp_f1'), ('joint_f1', 'joint_f1')):
                if abs(own[key] - metrics[official]) > 1e-12:
                    raise ValueError('Official metric differs: ' + cohort + '/' + method + '/' + key)
            write_json(target / 'metrics.json', metrics)
            report['outcomes_crosschecked'] += len(qs)
            report['checks'].append({'cohort': cohort, 'method': method, 'n': len(qs), 'metrics': metrics})
        indexed = {(row['question_id'], row['method']): row for row in all_rows}
        cases = []
        for q in qs:
            original, candidate = indexed[(q['id'], 'original_reader')], indexed[(q['id'], 'strong_reader')]
            if original['answer_f1'] == candidate['answer_f1']:
                continue
            cases.append({'question_id': q['id'], 'question': q['question'], 'type': q['type'], 'reference': refs[q['id']]['reference_answer'],
                          'original': original['parsed'], 'candidate': candidate['parsed'],
                          'f1_difference': candidate['answer_f1'] - original['answer_f1'],
                          'category': case_kind(original, candidate, refs[q['id']], namespace), 'autonomous_diagnosis': True})
        write_json(folder / (cohort + '_reader_cases.json'), cases)
        report['reader_cases'][cohort] = {'kinds': dict(Counter(row['category'] for row in cases)),
                                         'format_gain': sum(row['f1_difference'] for row in cases if row['category'] == 'format_or_short_answer_normalization') / len(qs),
                                         'other_net_difference': sum(row['f1_difference'] for row in cases if row['category'] != 'format_or_short_answer_normalization') / len(qs),
                                         'not_a_human_factual_accuracy_metric': True}
        report.setdefault('by_type_exploratory', {})[cohort] = {kind: pair_stats(all_rows, qs, refs, 'strong_reader', 'original_reader', subset=kind) for kind in ('comparison', 'bridge')}
    write_json(folder / 'official_crosscheck.json', report)
    write_json(root / 'research/large_study/official_crosscheck.json', report)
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
