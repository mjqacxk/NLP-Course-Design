"""Independently verify source isolation, local receipts and official scoring."""

import contextlib
import io
import sqlite3
import time
from contextlib import closing
from statistics import median
from unittest.mock import patch

from research.course_two_hop import MODEL, ROOT, read
from research.grounded_arithmetic_study import DATA, official_metric, request_inputs
from research.grounded_difference_safe import correct, scalar_answer
from research.grounded_difference_safe_study import CODE, REPORT, prepare, run, score_row
from research.grounded_difference_study import prepare as previous_study
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json


def verify():
    target, cohorts = prepare()
    protocol = read(target / 'protocol.json')['spec']
    assert all(sha256(DATA / name) == digest for name, digest in protocol['source_files'].items())
    for name in CODE:
        assert sha256(target / 'source_snapshot' / name) == protocol['code'][name] == sha256(ROOT / name)
    _, old = previous_study()
    excluded = {case['passage_sha256'] for cases in old.values() for case in cases}
    corpus = read(DATA / 'drop_dataset_train.json')
    with closing(sqlite3.connect((target / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        ledger = db.execute('SELECT id,state,receipt_sha256 FROM requests ORDER BY id').fetchall()
    receipts = {}
    failed = input_tokens = output_tokens = 0
    request_times = []
    for ident, state, digest in ledger:
        path = target / 'inference/requests' / (ident + '.json')
        assert sha256(path) == digest
        row = read(path)
        body = row['request_json']
        assert row['endpoint'] == 'http://127.0.0.1:8777/v1/chat/completions' and row['paid_api'] is False
        assert content_hash([row['endpoint'], body]) == ident
        assert body['model'] == MODEL and body['max_tokens'] == 192 and body['temperature'] == 0
        assert body['seed'] == 20261106 and body['chat_template_kwargs'] == {'enable_thinking': False}
        reason = row['response_json']['choices'][0]['finish_reason']
        assert (state == 'success' and reason == 'stop') or (state == 'failed' and reason == 'length')
        failed += int(state == 'failed')
        receipts[content_hash(body['messages'])] = row
        input_tokens += row['response_json']['usage']['prompt_tokens']
        output_tokens += row['response_json']['usage']['completion_tokens']
        request_times.append(row['elapsed_s'])
    metric = official_metric()
    contents, ids = set(), set()
    phases = {}
    changed = []
    post_times = []
    for phase, cases in cohorts.items():
        annotation, predictions, rows = {}, {name: {} for name in ('raw', 'format', 'candidate', 'previous')}, {}
        for case in cases:
            assert case['id'] not in ids and case['passage_sha256'] not in excluded | contents
            ids.add(case['id'])
            contents.add(case['passage_sha256'])
            original = corpus[case['passage_id']]
            assert content_hash(original['passage']) == case['passage_sha256']
            qa = next(q for q in original['qa_pairs'] if q['query_id'] == case['id'])
            assert qa['question'] == case['question'] and qa['answer'] == case['answer']
            assert case['evidence'] == [{'id': 'P1', 'text': original['passage']}]
            messages, schema = request_inputs(case, 'direct')
            row = read(target / 'answers' / phase / (case['id'] + '.json'))
            receipt = receipts[row['input_sha256']]
            body = receipt['request_json']
            assert row['input_sha256'] == content_hash(messages) and body['messages'] == messages
            assert body['response_format']['json_schema']['schema'] == schema
            choice = receipt['response_json']['choices'][0]
            assert choice['message']['content'] == row['raw']
            is_failure = choice['finish_reason'] == 'length'
            assert score_row(case, row['raw'], row['input_sha256'], is_failure) == row
            if row['parsed']:
                began = time.perf_counter()
                candidate = correct(case['question'], case['evidence'], row['parsed'])
                post_times.append(time.perf_counter() - began)
                assert candidate == row['candidate']
                for possibilities in candidate['bindings']:
                    for source in possibilities:
                        text = original['passage']
                        assert text[source['start']:source['end']] == source['literal']
                        assert text[source['end']:].startswith(source['unit_literal'])
                if row['scores']['format']['em'] != row['scores']['candidate']['em']:
                    changed.append({'phase': phase, 'id': case['id'], 'question': case['question'],
                                    'reference': case['answer'], 'original': row['parsed'],
                                    'format_answer': scalar_answer(row['parsed']['answer']),
                                    'candidate': candidate, 'before_em': row['scores']['format']['em'],
                                    'after_em': row['scores']['candidate']['em']})
            annotation[case['passage_id']] = {'qa_pairs': [qa]}
            for method in predictions:
                predictions[method][case['id']] = row.get('answers', {}).get(method, '')
            rows[case['id']] = row
        official = {}
        for method, prediction in predictions.items():
            with contextlib.redirect_stdout(io.StringIO()):
                em, f1 = metric.evaluate_json(annotation, prediction)
            assert abs(em - sum(row['scores'][method]['em'] for row in rows.values()) / len(cases)) < 1e-12
            assert abs(f1 - sum(row['scores'][method]['f1'] for row in rows.values()) / len(cases)) < 1e-12
            official[method] = {'em': float(em), 'f1': float(f1)}
        phases[phase] = official
    assert len(receipts) == len(ledger) == len(ids) == len(contents) == 340
    with patch('research.grounded_difference_safe_study.require_model'), patch(
            'httpx.Client.post', side_effect=AssertionError('Unexpected model call during resume')):
        with contextlib.redirect_stdout(io.StringIO()):
            replay = run(target, cohorts)
    with closing(sqlite3.connect((target / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        after = db.execute('SELECT id,state,receipt_sha256 FROM requests ORDER BY id').fetchall()
    assert ledger == after
    result = {'id': target.name, 'verified_requests': len(ledger), 'successful_generations': len(ledger) - failed,
              'length_failures_retained_in_every_denominator': failed, 'distinct_new_passages': len(contents),
              'excluded_previous_passages': len(excluded), 'source_snapshots_verified': len(CODE),
              'official_scores': phases, 'changed_answers': changed,
              'input_tokens': input_tokens, 'output_tokens': output_tokens,
              'request_median_s': median(request_times), 'postprocessing_median_ms': median(post_times) * 1000,
              'cached_resume': {'outcomes': 340, 'additional_model_requests': 0, 'ledger_unchanged': True},
              'stability_gate_passed': replay['stability_gate_passed'], 'paid_api_requests': 0, 'checked_at': now()}
    write_json(REPORT / 'verification.json', result)
    print('Verified340 human-labelled questions and local requests. Stability gate:', result['stability_gate_passed'])
    for phase, scores in phases.items():
        print(phase, scores)


if __name__ == '__main__':
    verify()
