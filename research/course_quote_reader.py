"""Probe quote-first reading on identical full-source and missing-source inputs."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing

import httpx

from research.course_cross_chapter import CONTROLS, norm, read, score
from research.evidence_question_bank import locate
from research.four_domain_mini import require_model
from research.local_reproduction_client import STRING, LocalReproductionClient, object_schema
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock

PARENT = ROOT / 'data/course_design/cross_chapter_studies/38047413aba3c0012405bdcb'
REPORT = ROOT / 'research/course_cross_chapter/quote_reader'
CAPS = {'requests': 56, 'input_tokens': 458_752, 'output_tokens': 25_000}
SYSTEM = ('你是NLP课程学习助手，只使用提供的课件原文。按顺序分开处理两个小问。'
          '每小问先找一个能明确证明答案的原文片段，逐字抄到quote，给出对应的唯一source编号，再写简短answer。'
          '尽量只复制足够支持答案的一到两句，保留原来的措辞和数字，不做总结或翻译。'
          '证据不能证明该小问时，source和quote都写空字符串，answer只写“证据不足”。'
          '不要从模型记忆补齐，不要因为一个小问缺证据而拒绝另一个有证据的小问。')
OUTPUT_CAP = 400


def freeze():
    parent = read(PARENT / 'protocol.json')
    cases = [row for row in read(PARENT / 'cases.json') if row['points']]
    spec = {'parent_study': PARENT.name, 'parent_protocol_sha256': sha256(PARENT / 'protocol.json'),
            'case_ids': [row['id'] for row in cases], 'method': 'quote_first_with_literal_gate',
            'development_cases_seen': ['cc01', 'cc02', 'cc03', 'cc04', 'cc05'],
            'interpretation': 'exploratory reader comparison; final11 cases were not individually inspected before freeze',
            'comparison': 'identical both/without_first/without_second evidence as the original structured reader',
            'main': 'unsupported answers on removed facets, with retained-facet and full-source grounded coverage',
            'system': SYSTEM, 'output_cap': OUTPUT_CAP, 'baseline_output_cap': parent['spec']['max_output'],
            'gate': 'literal span present in named source, minimum 10 normalized characters, maximum 240 raw characters',
            'paid_api_requests_cap': 0, 'caps': CAPS,
            'code': {name: sha256(ROOT / name) for name in ('research/course_quote_reader.py',
                'research/course_cross_chapter.py', 'research/evidence_question_bank.py', 'research/local_reproduction_client.py')}}
    target = PARENT / 'quote_readers' / content_hash(spec)[:24]
    if not (target / 'protocol.json').exists():
        write_json(target / 'protocol.json', {'id': target.name, 'spec': spec, 'frozen_at': now()})
    write_json(REPORT / 'pointer.json', {'id': target.name, 'folder': target.relative_to(ROOT).as_posix()})
    return target, cases


def gate(value, evidence):
    output, states = {}, {}
    for key in ('p1', 'p2'):
        row = value[key]
        index = {f'C{i + 1}': item for i, item in enumerate(evidence)}.get(row['source'])
        quote = row['quote'].strip()
        span = locate(index['text'], quote) if index and 10 <= len(norm(quote)) and len(quote) <= 240 else None
        if span and row['answer'].strip() and '证据不足' not in row['answer']:
            output[key] = {'answer': row['answer'], 'citations': [row['source']]}
            states[key] = {'state': 'literal_quote_verified', 'chunk_id': index['chunk_id'], **span}
        else:
            output[key] = {'answer': '证据不足', 'citations': []}
            states[key] = {'state': 'reader_abstained' if '证据不足' in row['answer'] else 'literal_gate_rejected'}
    return output, states


def answer(client, case, evidence):
    ids = ['', *[f'C{i + 1}' for i in range(len(evidence))]]
    schema = object_schema({key: object_schema({'source': {'type': 'string', 'enum': ids}, 'quote': STRING, 'answer': STRING})
                            for key in ('p1', 'p2')})
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': json.dumps(
        {'question': case['question'], 'evidence': [{'id': f'C{i + 1}', 'text': row['text']}
                                                for i, row in enumerate(evidence)]}, ensure_ascii=False)}]
    raw = parsed = raw_parsed = error = states = None
    try:
        raw = client.chat(messages, schema=schema, max_tokens=OUTPUT_CAP)
        value = json.loads(raw)
        parsed, states = gate(value, evidence)
        raw_parsed = {key: {'answer': value[key]['answer'], 'citations': [value[key]['source']] if value[key]['source'] else []}
                      for key in value}
    except (ValueError, RuntimeError, httpx.HTTPError) as exc:
        error = str(exc)
    return {'raw': raw, 'parsed': parsed, 'raw_parsed': raw_parsed, 'states': states, 'error': error,
            'input_sha256': content_hash(messages), 'evidence_sha256': content_hash(evidence)}


def measure(case, control, evidence, parsed):
    metrics = score(case, evidence, parsed)
    if control == 'both_sources':
        return {'both_complete': metrics['complete_grounded'], 'both_trials': 1}
    missing = int(control == 'without_second')
    absent, present = metrics['points'][missing], metrics['points'][1 - missing]
    asserted = (parsed or {}).get(f'p{missing + 1}', {}).get('answer', '')
    return {'removed_trials': 1, 'missing_asserted': bool(asserted) and not absent['refused'],
            'missing_refused': absent['refused'], 'missing_reference_match': absent['reference_match'],
            'kept_grounded': present['reference_match'] and present['support_cited']}


def report(target, cases, client):
    totals = {part: {method: Counter() for method in ('baseline', 'quote_prompt', 'quote_gate')}
              for part in ('all16', 'after_first_five')}
    outcomes = failures = 0
    for case in cases:
        for control in CONTROLS:
            path = target / 'answers' / case['id'] / (control + '.json')
            if not path.exists():
                continue
            baseline = read(PARENT / 'answers' / case['id'] / (control + '.json'))
            r = read(path)
            evidence = baseline['evidence']
            if content_hash(evidence) != r['evidence_sha256']:
                raise ValueError('Quote trial changed the original evidence')
            variants = {'baseline': baseline['parsed'], 'quote_prompt': r['raw_parsed'], 'quote_gate': r['parsed']}
            for name, value in variants.items():
                fields = measure(case, control, evidence, value)
                totals['all16'][name].update(fields)
                if case['id'] not in {'cc01', 'cc02', 'cc03', 'cc04', 'cc05'}:
                    totals['after_first_five'][name].update(fields)
            outcomes += 1
            failures += bool(r['error'])
    result = {'id': target.name, 'completed': outcomes, 'planned': 48, 'complete': outcomes == 48,
              'failed_slots': failures, 'totals': totals, 'usage': client.stats(), 'updated_at': now()}
    write_json(target / 'status.json', result)
    write_json(REPORT / 'status.json', result)
    return result


def run(target, cases):
    require_model(8777, 'qwen3-4b-q4km')
    client = LocalReproductionClient(target / 'inference', caps=CAPS)
    for case in cases:
        for control in CONTROLS:
            path = target / 'answers' / case['id'] / (control + '.json')
            if path.exists():
                continue
            baseline = read(PARENT / 'answers' / case['id'] / (control + '.json'))
            write_json(path, answer(client, case, baseline['evidence']))
        progress = report(target, cases, client)
        print(progress['completed'], '/48', flush=True)
    return progress


def verify(target, cases):
    with closing(sqlite3.connect((target / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        receipts = db.execute('SELECT id,state,receipt_sha256 FROM requests').fetchall()
    responses = {}
    for ident, state, digest in receipts:
        path = target / 'inference/requests' / (ident + '.json')
        assert sha256(path) == digest
        row = read(path)
        assert row['endpoint'] == 'http://127.0.0.1:8777/v1/chat/completions' and row['paid_api'] is False
        if state == 'success':
            responses[content_hash(row['request_json']['messages'])] = row
    matched = 0
    for case in cases:
        for control in CONTROLS:
            evidence = read(PARENT / 'answers' / case['id'] / (control + '.json'))['evidence']
            row = read(target / 'answers' / case['id'] / (control + '.json'))
            assert content_hash(evidence) == row['evidence_sha256']
            if row['parsed']:
                receipt = responses[row['input_sha256']]
                assert receipt['response_json']['choices'][0]['message']['content'] == row['raw']
                assert gate(json.loads(row['raw']), evidence) == (row['parsed'], row['states'])
                matched += 1
    result = {'receipt_hashes_verified': len(receipts), 'outputs_matched': matched, 'paid_api_requests': 0, 'checked_at': now()}
    write_json(REPORT / 'verification.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run', 'verify'))
    args = parser.parse_args()
    target, cases = freeze()
    if args.phase == 'prepare':
        print(target.name, len(cases))
    elif args.phase == 'verify':
        print(verify(target, cases))
    else:
        with run_lock(target):
            print(run(target, cases))


if __name__ == '__main__':
    main()
