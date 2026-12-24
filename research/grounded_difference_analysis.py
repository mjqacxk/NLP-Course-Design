"""Replay official scoring, inspect all changed answers, and measure correction overhead."""

import contextlib
import io
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from statistics import median
from unittest.mock import patch

from research.course_two_hop import read
from research.grounded_arithmetic_study import official_metric, paired
from research.grounded_difference import correct
from research.grounded_difference_study import REPORT, prepare
from research.grounded_difference_resume import run, verify
from research.paper_protocol import content_hash
from research.reproduction_io import now, write_json


def official_scores(metric, cases, rows):
    annotation = {
        case['passage_id']: {'qa_pairs': [{'query_id': case['id'], 'answer': case['answer'],
                                          'validated_answers': case['validated_answers']}]}
        for case in cases
    }
    scores = {}
    for method in ('baseline', 'corrected', 'unbound'):
        predictions = {case['id']: (rows[case['id']]['parsed'] or {}).get('answer', '') if method == 'baseline'
                       else rows[case['id']][method]['answer'] for case in cases}
        with contextlib.redirect_stdout(io.StringIO()):
            em, f1 = metric.evaluate_json(annotation, predictions)
        assert abs(em - sum(rows[case['id']][method + '_score']['em'] for case in cases) / len(cases)) < 1e-12
        assert abs(f1 - sum(rows[case['id']][method + '_score']['f1'] for case in cases) / len(cases)) < 1e-12
        scores[method] = {'official_em': float(em), 'official_f1': float(f1)}
    return scores


def analyze():
    target, cohorts = prepare()
    verification = verify(target, cohorts)
    metric = official_metric()
    analysis = {'scope': 'secondary descriptive analysis after the frozen400-question validation',
                'raw_verification': verification, 'phases': {}, 'changed_answers': []}
    durations = []
    for phase, cases in cohorts.items():
        rows = {case['id']: read(target / 'answers' / phase / (case['id'] + '.json')) for case in cases}
        groups = defaultdict(list)
        for case in cases:
            row = rows[case['id']]
            question = case['question'].lower()
            unit = 'years' if 'years' in question else 'percent' if 'percent' in question else 'yards' if 'yards' in question else 'other'
            groups['unit_' + unit].append(case)
            groups['source_' + case['passage_id'].split('_')[0]].append(case)
            began = time.perf_counter()
            corrected = correct(case['question'], case['evidence'], row['parsed']) if row['parsed'] else row['corrected']
            durations.append(time.perf_counter() - began)
            assert corrected == row['corrected']
            index = {item['id']: item['text'] for item in case['evidence']}
            for possibilities in corrected['bindings']:
                for source in possibilities:
                    assert index[source['source']][source['start']:source['end']] == source['literal']
            if row['baseline_score']['em'] != row['corrected_score']['em']:
                analysis['changed_answers'].append({
                    'phase': phase, 'id': case['id'], 'passage_id': case['passage_id'],
                    'question': case['question'], 'reference': case['answer'],
                    'original': row['parsed'], 'corrected': corrected,
                    'before_em': row['baseline_score']['em'], 'after_em': row['corrected_score']['em'],
                })
        strata = {}
        for group, selected in groups.items():
            strata[group] = paired(
                [rows[case['id']]['baseline_score']['em'] for case in selected],
                [rows[case['id']]['corrected_score']['em'] for case in selected])
        analysis['phases'][phase] = {'official_scores': official_scores(metric, cases, rows),
                                    'secondary_strata': strata}
    analysis['postprocessing_latency_ms'] = {
        'n': len(durations), 'median': median(durations) * 1000, 'maximum': max(durations) * 1000,
        'total': sum(durations) * 1000,
    }
    with closing(sqlite3.connect((target / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        before = db.execute('SELECT id,state,receipt_sha256 FROM requests ORDER BY id').fetchall()
    with patch('research.grounded_difference_study.require_model'), patch(
            'httpx.Client.post', side_effect=AssertionError('Unexpected model request during cached resume')):
        with contextlib.redirect_stdout(io.StringIO()):
            replay = run(target, cohorts, tuple(cohorts))
    with closing(sqlite3.connect((target / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        after = db.execute('SELECT id,state,receipt_sha256 FROM requests ORDER BY id').fetchall()
    assert before == after and len(after) == 400
    analysis['resume'] = {'outcomes_replayed': 424, 'additional_model_requests': 0,
                          'ledger_and_receipt_hashes_unchanged': True}
    analysis['stability_gate_passed'] = replay['stability_gate_passed']
    analysis['analysis_hash'] = content_hash({key: value for key, value in analysis.items()
                                             if key != 'postprocessing_latency_ms'})
    analysis['checked_at'] = now()
    write_json(REPORT / 'analysis.json', analysis)
    print('Verified400 original requests, replayed424 outcomes, stable gate:', analysis['stability_gate_passed'])
    for phase in ('confirmation', 'replication'):
        print(phase, analysis['phases'][phase]['official_scores'])


if __name__ == '__main__':
    analyze()
