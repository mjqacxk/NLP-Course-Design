"""Frozen independent validation of source-bound difference correction."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from statistics import median

from research.course_two_hop import MODEL, ROOT, read
from research.four_domain_mini import require_model
from research.grounded_arithmetic_study import DATA, measure, official_metric, paired, request_inputs, sample
from research.grounded_difference import correct
from research.local_reproduction_client import LocalReproductionClient
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock

PARENT = ROOT / 'data/course_design/grounded_arithmetic_studies/45e59d95ae636f546e2fc374'
REPORT = ROOT / 'research/grounded_difference'
CAPS = {'requests': 420, 'input_tokens': 3_440_640, 'output_tokens': 80_640}
CODE = ('research/grounded_difference.py', 'research/grounded_difference_study.py',
        'research/grounded_arithmetic.py', 'research/grounded_arithmetic_study.py',
        'research/local_reproduction_client.py')


def prepare():
    path = REPORT / 'pointer.json'
    if path.exists():
        target = ROOT / read(path)['folder']
        protocol = read(target / 'protocol.json')
        assert target.name == content_hash(protocol['spec'])[:24]
        for name, digest in protocol['spec']['code'].items():
            if sha256(ROOT / name) != digest:
                raise ValueError('Frozen validation code changed')
        cohorts = read(target / 'cohorts.json')
        assert content_hash(cohorts) == protocol['spec']['cohorts_sha256']
        return target, cohorts
    training, _ = sample('train', 224, set())
    development, replication = training[:24], training[24:]
    excluded = {row['passage_sha256'] for row in training}
    confirmation, _ = sample('dev', 200, excluded)
    assert development == read(PARENT / 'cohorts.json')['development']
    cohorts = {'development': development, 'confirmation': confirmation, 'replication': replication}
    contents = [case['passage_sha256'] for cases in cohorts.values() for case in cases]
    assert len(contents) == len(set(contents)) == 424
    spec = {
        'task': 'DROP human-labelled numeric difference questions, reader optimization with oracle passage',
        'parent_development': PARENT.relative_to(ROOT).as_posix(),
        'parent_protocol_sha256': sha256(PARENT / 'protocol.json'),
        'cohorts_sha256': content_hash(cohorts),
        'cohorts': {'development': '24 previously inspected official-train passages',
                    'confirmation': '200 official-dev passages',
                    'replication': '200 unused official-train passages'},
        'independence': 'one question per distinct passage ID and passage content hash; wiki_url metadata is unreliable',
        'primary': 'source-bound correction versus the identical model response before correction, official EM',
        'ablation': 'same calculation correction without binding operands to original evidence',
        'stability_gate': 'positive exact-match difference, paired bootstrap lower bound >0, '
                          'two-sided exact McNemar p<0.05 in each 200-question cohort; both cohorts complete',
        'method_selection': 'development only: opaque-ID program reader lost 4/24 versus direct; '
                            'source-bound correction improved direct from19/24 to20/24',
        'no_optional_stopping': 'run all400 independent validation questions regardless of intermediate results',
        'model': MODEL, 'output_cap': 192, 'caps': CAPS,
        'paid_api_requests_cap': 0,
        'source_files': {name: sha256(DATA / name) for name in
                         ('drop_dataset_train.json', 'drop_dataset_dev.json', 'drop_eval.py', 'license.txt')},
        'code': {name: sha256(ROOT / name) for name in CODE},
    }
    target = ROOT / 'data/course_design/grounded_difference_studies' / content_hash(spec)[:24]
    write_json(target / 'protocol.json', {'id': target.name, 'spec': spec, 'frozen_at': now()})
    write_json(target / 'cohorts.json', cohorts)
    write_json(path, {'id': target.name, 'folder': target.relative_to(ROOT).as_posix()})
    return target, cohorts


def outcome(case, original):
    metric = official_metric()
    raw = original['raw']
    parsed = json.loads(raw)
    corrected = correct(case['question'], case['evidence'], parsed)
    unbound = correct(case['question'], case['evidence'], parsed, require_binding=False)
    return {
        'input_sha256': original['input_sha256'], 'raw': raw, 'parsed': parsed,
        'baseline_score': measure(metric, parsed['answer'], case),
        'corrected': corrected, 'corrected_score': measure(metric, corrected['answer'], case),
        'unbound': unbound, 'unbound_score': measure(metric, unbound['answer'], case),
    }


def report(target, cohorts, client):
    result = {'id': target.name, 'phases': {}, 'usage': client.stats(), 'updated_at': now()}
    for phase, cases in cohorts.items():
        baseline, corrected, unbound = [], [], []
        states = Counter()
        changes = []
        for case in cases:
            path = target / 'answers' / phase / (case['id'] + '.json')
            if not path.exists():
                continue
            row = read(path)
            baseline.append(row['baseline_score']['em'])
            corrected.append(row['corrected_score']['em'])
            unbound.append(row['unbound_score']['em'])
            states[row['corrected']['state']] += 1
            if row['baseline_score']['em'] != row['corrected_score']['em']:
                changes.append({'id': case['id'], 'before': row['baseline_score']['em'],
                                'after': row['corrected_score']['em']})
        if baseline:
            result['phases'][phase] = {
                'complete': len(baseline) == len(cases), 'planned': len(cases),
                'primary': paired(baseline, corrected), 'unbound_vs_baseline': paired(baseline, unbound),
                'grounding_ablation': paired(unbound, corrected), 'states': states, 'changed_scores': changes,
            }
    result['stability_gate_passed'] = all(
        phase in result['phases'] and result['phases'][phase]['complete']
        and result['phases'][phase]['primary']['paired_95ci'][0] > 0
        and result['phases'][phase]['primary']['exact_p'] < .05
        for phase in ('confirmation', 'replication'))
    write_json(target / 'status.json', result)
    write_json(REPORT / 'status.json', result)
    return result


def run(target, cohorts, phases):
    client = LocalReproductionClient(target / 'inference', caps=CAPS)
    require_model(8777, MODEL)
    for phase in phases:
        for index, case in enumerate(cohorts[phase], 1):
            path = target / 'answers' / phase / (case['id'] + '.json')
            if path.exists():
                continue
            if phase == 'development':
                parent = PARENT / 'answers/development' / case['id'] / 'direct.json'
                original = read(parent)
                row = {**outcome(case, original), 'reused_from': parent.relative_to(ROOT).as_posix(),
                       'reused_sha256': sha256(parent)}
            else:
                messages, schema = request_inputs(case, 'direct')
                raw = client.chat(messages, schema=schema, max_tokens=192)
                row = outcome(case, {'input_sha256': content_hash(messages), 'raw': raw})
            write_json(path, row)
            if index % 10 == 0:
                progress = report(target, cohorts, client)['phases'][phase]['primary']
                print(phase, index, '/', len(cohorts[phase]), progress, flush=True)
        report(target, cohorts, client)
    return report(target, cohorts, client)


def verify(target, cohorts):
    protocol = read(target / 'protocol.json')['spec']
    for name, digest in protocol['source_files'].items():
        assert sha256(DATA / name) == digest
    with closing(sqlite3.connect((target / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        ledger = db.execute('SELECT id,state,receipt_sha256 FROM requests').fetchall()
    receipts = {}
    times = []
    input_tokens = output_tokens = 0
    for ident, state, digest in ledger:
        path = target / 'inference/requests' / (ident + '.json')
        assert state == 'success' and sha256(path) == digest
        receipt = read(path)
        assert receipt['endpoint'] == 'http://127.0.0.1:8777/v1/chat/completions' and receipt['paid_api'] is False
        body = receipt['request_json']
        assert content_hash([receipt['endpoint'], body]) == ident
        assert body['model'] == MODEL and body['max_tokens'] == 192 and body['temperature'] == 0
        assert body['chat_template_kwargs'] == {'enable_thinking': False}
        receipts[content_hash(body['messages'])] = receipt
        times.append(receipt['elapsed_s'])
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
                assert sha256(parent) == row['reused_sha256']
                assert read(parent)['raw'] == row['raw']
                reused += 1
            else:
                receipt = receipts[row['input_sha256']]
                body = receipt['request_json']
                assert body['messages'] == messages
                assert body['response_format']['json_schema']['schema'] == schema
                assert receipt['response_json']['choices'][0]['message']['content'] == row['raw']
                checked += 1
            expected = outcome(case, row)
            assert all(row[key] == value for key, value in expected.items())
    assert checked == len(ledger) == len(receipts) == 400 and reused == 24
    result = {'verified_raw_requests': checked, 'reused_development_answers': reused,
              'source_hashes_verified': len(protocol['source_files']), 'distinct_passage_hashes': len(contents),
              'input_tokens': input_tokens, 'output_tokens': output_tokens,
              'median_latency_s': median(times), 'paid_api_requests': 0, 'checked_at': now()}
    write_json(REPORT / 'verification.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'development', 'confirmation', 'replication', 'all', 'status', 'verify'))
    args = parser.parse_args()
    target, cohorts = prepare()
    if args.phase == 'verify':
        print(verify(target, cohorts))
    elif args.phase in {'prepare', 'status'}:
        print(report(target, cohorts, LocalReproductionClient(target / 'inference', caps=CAPS)))
    else:
        with run_lock(target):
            phases = tuple(cohorts) if args.phase == 'all' else (args.phase,)
            print(run(target, cohorts, phases))


if __name__ == '__main__':
    main()
