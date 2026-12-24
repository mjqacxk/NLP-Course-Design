"""Resume the frozen study, retaining length-limited generations as shared errors."""

import argparse
import json
import sqlite3
from contextlib import closing
from statistics import median

from research.course_two_hop import MODEL, ROOT, read
from research.grounded_arithmetic_study import DATA, request_inputs
from research.grounded_difference_study import REPORT, outcome, prepare, run as original_run
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock


def failure_result(receipt):
    choice = receipt['response_json']['choices'][0]
    if choice['finish_reason'] != 'length':
        raise ValueError('Only the observed output-length failure has a continuation rule')
    result = {'answer': '', 'state': 'generation_failure', 'bindings': []}
    return {'input_sha256': content_hash(receipt['request_json']['messages']),
            'raw': choice['message']['content'], 'parsed': None,
            'baseline_score': {'em': 0., 'f1': 0.}, 'corrected': result,
            'corrected_score': {'em': 0., 'f1': 0.}, 'unbound': result,
            'unbound_score': {'em': 0., 'f1': 0.},
            'failure': {'finish_reason': 'length', 'request_id': receipt['id'],
                        'policy': 'zero score in both methods, retained in original denominator, no retry'}}


def materialize_failures(target, cohorts):
    lookup = {content_hash(request_inputs(case, 'direct')[0]): (phase, case)
              for phase, cases in cohorts.items() for case in cases if phase != 'development'}
    with closing(sqlite3.connect((target / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        failed = db.execute("SELECT id,receipt_sha256 FROM requests WHERE state='failed'").fetchall()
    count = 0
    for ident, digest in failed:
        receipt_path = target / 'inference/requests' / (ident + '.json')
        assert sha256(receipt_path) == digest
        receipt = read(receipt_path)
        row = failure_result(receipt)
        phase, case = lookup[row['input_sha256']]
        path = target / 'answers' / phase / (case['id'] + '.json')
        if path.exists():
            assert read(path) == row
        else:
            write_json(path, row)
            count += 1
    return count


def run(target, cohorts, phases):
    while True:
        try:
            return original_run(target, cohorts, phases)
        except (ValueError, RuntimeError):
            if not materialize_failures(target, cohorts):
                raise


def verify(target, cohorts):
    protocol = read(target / 'protocol.json')['spec']
    for name, digest in protocol['source_files'].items():
        assert sha256(DATA / name) == digest
    with closing(sqlite3.connect((target / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        ledger = db.execute('SELECT id,state,receipt_sha256 FROM requests').fetchall()
    receipts = {}
    elapsed = []
    input_tokens = output_tokens = failed = 0
    for ident, state, digest in ledger:
        path = target / 'inference/requests' / (ident + '.json')
        assert sha256(path) == digest
        receipt = read(path)
        assert receipt['endpoint'] == 'http://127.0.0.1:8777/v1/chat/completions' and receipt['paid_api'] is False
        body = receipt['request_json']
        assert content_hash([receipt['endpoint'], body]) == ident
        assert body['model'] == MODEL and body['max_tokens'] == 192 and body['temperature'] == 0
        assert body['chat_template_kwargs'] == {'enable_thinking': False}
        if state != 'success':
            assert state == 'failed'
            failure_result(receipt)
            failed += 1
        else:
            assert receipt['response_json']['choices'][0]['finish_reason'] == 'stop'
        receipts[content_hash(body['messages'])] = receipt
        elapsed.append(receipt['elapsed_s'])
        input_tokens += receipt['response_json']['usage']['prompt_tokens']
        output_tokens += receipt['response_json']['usage']['completion_tokens']
    checked = reused = 0
    contents = set()
    for phase, cases in cohorts.items():
        for case in cases:
            assert case['passage_sha256'] not in contents
            contents.add(case['passage_sha256'])
            row = read(target / 'answers' / phase / (case['id'] + '.json'))
            messages, schema = request_inputs(case, 'direct')
            assert row['input_sha256'] == content_hash(messages)
            if phase == 'development':
                parent = ROOT / row['reused_from']
                assert sha256(parent) == row['reused_sha256'] and read(parent)['raw'] == row['raw']
                reused += 1
                expected = outcome(case, row)
            else:
                receipt = receipts[row['input_sha256']]
                body = receipt['request_json']
                assert body['messages'] == messages
                assert body['response_format']['json_schema']['schema'] == schema
                assert receipt['response_json']['choices'][0]['message']['content'] == row['raw']
                expected = failure_result(receipt) if row.get('failure') else outcome(case, row)
                checked += 1
            assert all(row[key] == value for key, value in expected.items())
    assert checked == len(ledger) == len(receipts) == 400 and reused == 24
    result = {'verified_raw_requests': checked, 'successful_generations': checked - failed,
              'failed_generations_scored_zero_in_both_methods': failed,
              'reused_development_answers': reused, 'source_hashes_verified': len(protocol['source_files']),
              'distinct_passage_hashes': len(contents), 'input_tokens': input_tokens, 'output_tokens': output_tokens,
              'median_latency_s': median(elapsed), 'paid_api_requests': 0, 'checked_at': now()}
    write_json(REPORT / 'verification.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('run', 'verify'))
    args = parser.parse_args()
    target, cohorts = prepare()
    if args.phase == 'verify':
        print(verify(target, cohorts))
    else:
        amendment = target / 'length_failure_amendment.json'
        if not amendment.exists():
            write_json(amendment, {'recorded_at': now(), 'observed_at_trial': 130,
                'policy': 'retain each length-limited generation as zero in both methods; no retry or replacement',
                'unchanged': 'frozen method, prompts, sources, question IDs, output cap, stability gate',
                'continuation_code_sha256': sha256(ROOT / 'research/grounded_difference_resume.py')})
        with run_lock(target):
            print(run(target, cohorts, tuple(cohorts)))


if __name__ == '__main__':
    main()
