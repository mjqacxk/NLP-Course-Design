"""Fresh validation against scalar normalization, with unit and multistep safeguards."""

import argparse
import json
import re
from contextlib import closing

from research.course_two_hop import MODEL, ROOT, read
from research.four_domain_mini import require_model
from research.grounded_arithmetic import quantities
from research.grounded_arithmetic_study import DATA, QUESTION_PATTERN, measure, official_metric, paired, request_inputs
from research.grounded_difference_safe import correct, scalar_answer
from research.grounded_difference_study import prepare as previous_study
from research.local_reproduction_client import LocalReproductionClient
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock

REPORT = ROOT / 'research/grounded_difference_safe'
CAPS = {'requests': 360, 'input_tokens': 2_949_120, 'output_tokens': 69_120}
CODE = ('research/grounded_difference_safe.py', 'research/grounded_difference_safe_study.py',
        'research/grounded_arithmetic.py', 'research/grounded_arithmetic_study.py',
        'research/grounded_difference.py', 'research/local_reproduction_client.py')


def collect(excluded, percentage_only):
    result = []
    for ident, page in read(DATA / 'drop_dataset_train.json').items():
        digest = content_hash(page['passage'])
        if digest in excluded or len(page['passage']) > 5000:
            continue
        eligible = [q for q in page['qa_pairs'] if q['answer'].get('number')
                    and re.search(QUESTION_PATTERN, q['question'], re.I)
                    and (not percentage_only or 'percent' in q['question'].lower())]
        if not eligible or not 2 <= len(quantities([{'id': 'P1', 'text': page['passage']}])) <= 70:
            continue
        question = min(eligible, key=lambda q: content_hash(['safe-selection-v1', q['query_id']]))
        result.append({'id': question['query_id'], 'passage_id': ident,
                       'evidence': [{'id': 'P1', 'text': page['passage']}],
                       'question': question['question'], 'answer': question['answer'],
                       'validated_answers': question.get('validated_answers', []),
                       'passage_sha256': digest})
    return sorted(result, key=lambda case: content_hash(['safe-cohort-v1', case['passage_id']]))


def prepare():
    pointer = REPORT / 'pointer.json'
    if pointer.exists():
        target = ROOT / read(pointer)['folder']
        protocol = read(target / 'protocol.json')['spec']
        assert target.name == content_hash(protocol)[:24]
        assert all(sha256(ROOT / name) == digest for name, digest in protocol['code'].items())
        cohorts = read(target / 'cohorts.json')
        assert content_hash(cohorts) == protocol['cohorts_sha256']
        return target, cohorts
    previous, old_cohorts = previous_study()
    excluded = {case['passage_sha256'] for cases in old_cohorts.values() for case in cases}
    mixed = collect(excluded, False)[:100]
    excluded |= {case['passage_sha256'] for case in mixed}
    percentage = collect(excluded, True)
    if len(mixed) != 100 or len(percentage) < 240:
        raise ValueError(f'Not enough distinct passages: mixed={len(mixed)}, percentage={len(percentage)}')
    cohorts = {'confirmation_percent': percentage[:120], 'replication_percent': percentage[120:240],
               'mixed_regression': mixed}
    hashes = [case['passage_sha256'] for cases in cohorts.values() for case in cases]
    assert len(hashes) == len(set(hashes)) == 340
    spec = {
        'task': 'explicit percentage difference questions; secondary mixed difference regression',
        'development_data': previous.relative_to(ROOT).as_posix(),
        'development_protocol_sha256': sha256(previous / 'protocol.json'),
        'development_use': 'prior400 validation questions become development/diagnostic data for this version',
        'selection': 'fixed numeric difference regex; primary also requires percent in question; '
                     'one question per passage, ID-hash order, no model-outcome filtering',
        'cohorts_sha256': content_hash(cohorts), 'eligible_unused_percent_passages': len(percentage),
        'cohorts': {'confirmation_percent': 120, 'replication_percent': 120, 'mixed_regression': 100},
        'primary': 'unit-aware source-bound correction versus the SAME response with scalar normalization only',
        'controls': ['raw response', 'scalar normalization only', 'previous correction after scalar normalization'],
        'stability_gate': 'both120-question primary cohorts complete, paired95CI lower>0 and exact McNemar p<0.05; '
                          'mixed100 regression net EM change>=0; run all340 regardless of interim results',
        'failure_policy': 'length-limited generations retained with zero EM/F1 for every method, no retry/replacement',
        'model': MODEL, 'output_cap': 192, 'caps': CAPS, 'paid_api_requests_cap': 0,
        'source_files': {name: sha256(DATA / name) for name in
                         ('drop_dataset_train.json', 'drop_dataset_dev.json', 'drop_eval.py', 'license.txt')},
        'code': {name: sha256(ROOT / name) for name in CODE},
    }
    target = ROOT / 'data/course_design/grounded_difference_safe_studies' / content_hash(spec)[:24]
    write_json(target / 'protocol.json', {'id': target.name, 'spec': spec, 'frozen_at': now()})
    write_json(target / 'cohorts.json', cohorts)
    write_json(pointer, {'id': target.name, 'folder': target.relative_to(ROOT).as_posix()})
    return target, cohorts


def score_row(case, raw, input_hash, failed=False):
    if failed:
        scores = {name: {'em': 0., 'f1': 0.} for name in ('raw', 'format', 'candidate', 'previous')}
        return {'input_sha256': input_hash, 'raw': raw, 'parsed': None, 'failure': 'length',
                'scores': scores, 'candidate': {'answer': '', 'state': 'generation_failure', 'bindings': []}}
    from research.grounded_difference import correct as previous_correct
    metric = official_metric()
    parsed = json.loads(raw)
    candidate = correct(case['question'], case['evidence'], parsed)
    previous = previous_correct(case['question'], case['evidence'], parsed)
    answers = {'raw': parsed['answer'], 'format': scalar_answer(parsed['answer']),
               'candidate': candidate['answer'], 'previous': scalar_answer(previous['answer'])}
    return {'input_sha256': input_hash, 'raw': raw, 'parsed': parsed, 'candidate': candidate,
            'answers': answers, 'scores': {name: measure(metric, answer, case) for name, answer in answers.items()}}


def truncation(client, messages):
    with closing(client.db()) as db:
        failed = db.execute("SELECT id,receipt_sha256 FROM requests WHERE state='failed'").fetchall()
    for ident, digest in failed:
        path = client.folder / 'requests' / (ident + '.json')
        assert sha256(path) == digest
        row = read(path)
        if row['request_json']['messages'] == messages and row['response_json']['choices'][0]['finish_reason'] == 'length':
            return row['response_json']['choices'][0]['message']['content']
    raise ValueError('No matching output-length failure receipt')


def report(target, cohorts, client):
    result = {'id': target.name, 'phases': {}, 'usage': client.stats(), 'updated_at': now()}
    for phase, cases in cohorts.items():
        scores = {name: [] for name in ('raw', 'format', 'candidate', 'previous')}
        states = {}
        for case in cases:
            path = target / 'answers' / phase / (case['id'] + '.json')
            if not path.exists():
                continue
            row = read(path)
            for name in scores:
                scores[name].append(row['scores'][name]['em'])
            state = row['candidate']['state']
            states[state] = states.get(state, 0) + 1
        if scores['raw']:
            result['phases'][phase] = {
                'complete': len(scores['raw']) == len(cases), 'planned': len(cases),
                'primary': paired(scores['format'], scores['candidate']),
                'format_only_vs_raw': paired(scores['raw'], scores['format']),
                'safe_vs_previous': paired(scores['previous'], scores['candidate']), 'states': states}
    result['stability_gate_passed'] = all(
        phase in result['phases'] and result['phases'][phase]['complete']
        and result['phases'][phase]['primary']['paired_95ci'][0] > 0
        and result['phases'][phase]['primary']['exact_p'] < .05
        for phase in ('confirmation_percent', 'replication_percent'))
    regression = result['phases'].get('mixed_regression')
    result['stability_gate_passed'] &= bool(regression and regression['complete']
                                            and regression['primary']['difference'] >= 0)
    write_json(target / 'status.json', result)
    write_json(REPORT / 'status.json', result)
    return result


def run(target, cohorts):
    client = LocalReproductionClient(target / 'inference', caps=CAPS)
    require_model(8777, MODEL)
    for phase, cases in cohorts.items():
        for index, case in enumerate(cases, 1):
            path = target / 'answers' / phase / (case['id'] + '.json')
            if path.exists():
                continue
            messages, schema = request_inputs(case, 'direct')
            failed = False
            try:
                raw = client.chat(messages, schema=schema, max_tokens=192)
            except (ValueError, RuntimeError):
                raw = truncation(client, messages)
                failed = True
            write_json(path, score_row(case, raw, content_hash(messages), failed))
            if index % 10 == 0:
                status = report(target, cohorts, client)
                print(phase, index, '/', len(cases), status['phases'][phase]['primary'], flush=True)
        report(target, cohorts, client)
    return report(target, cohorts, client)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run', 'status'))
    args = parser.parse_args()
    target, cohorts = prepare()
    if args.phase == 'run':
        with run_lock(target):
            print(run(target, cohorts))
    else:
        print(report(target, cohorts, LocalReproductionClient(target / 'inference', caps=CAPS)))


if __name__ == '__main__':
    main()
