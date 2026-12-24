"""Verify local receipts and audit the completed course composition diagnostics."""

import json
import re
import sqlite3
from contextlib import closing
from fractions import Fraction
from statistics import median

from research.course_composition_reader import prepare
from research.course_composition_screen import CONDITIONS, freeze
from research.course_two_hop import MODEL, REPORT, ROOT, SOURCE, norm, read
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json

NUMERIC_REFERENCE = {'cp01': Fraction(1, 5), 'cp02': 20, 'cp05': 97, 'cp07': 6, 'cp08': 8}
INCLUDED = {*NUMERIC_REFERENCE, 'cp06'}
EXCLUDED = {
    'cp03': 'Storage suitability is underspecified and several designs can satisfy the scenario.',
    'cp04': 'Node labels and the exact display-name spelling are not consistently defined by the course diagram.',
}


def matches(case_id, answer):
    if case_id in NUMERIC_REFERENCE:
        # This offline scorer reads final answers only. It never supplies operands to a reader.
        final = answer.rsplit('=', 1)[-1].strip()
        tokens = re.findall(r'-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?', final)
        if len(tokens) != 1:
            return False
        try:
            value = Fraction(tokens[0])
        except (ValueError, ZeroDivisionError):
            return False
        if case_id == 'cp05' and '美元' in final and '万' not in final:
            value /= 10_000
        return value == NUMERIC_REFERENCE[case_id]
    if case_id == 'cp06':
        text = norm(answer)
        first_allowed = any(phrase in text for phrase in ('前一种操作可以', '前一种可以', '单词删除可以'))
        boundary = any(phrase in text for phrase in ('长度为0', '长度为零', '长度是0', '长度等于0'))
        violation = any(phrase in text for phrase in ('违反限制', '违反约束', '不满足限制', '不符合限制'))
        return first_allowed and boundary and violation
    raise ValueError('Excluded draft must not be scored as an ordinary answerable question')


def verify(target, cases):
    protocol = read(target / 'protocol.json')
    assert target.name == content_hash(protocol['spec'])[:24]
    assert content_hash(cases) == protocol['spec']['cases_sha256']
    with closing(sqlite3.connect((target / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        ledger = db.execute('SELECT id,state,receipt_sha256 FROM requests').fetchall()
    receipts = {}
    input_tokens = output_tokens = 0
    elapsed = []
    for ident, state, digest in ledger:
        path = target / 'inference/requests' / (ident + '.json')
        assert state == 'success' and sha256(path) == digest
        receipt = read(path)
        body = receipt['request_json']
        assert content_hash([receipt['endpoint'], body]) == ident
        assert receipt['endpoint'] == 'http://127.0.0.1:8777/v1/chat/completions'
        assert receipt['paid_api'] is False and body['model'] == MODEL
        assert body['max_tokens'] == protocol['spec']['output_cap'] == 192
        assert body['temperature'] == 0 and body['seed'] == 20261106
        assert body['chat_template_kwargs'] == {'enable_thinking': False}
        assert receipt['response_json']['choices'][0]['finish_reason'] == 'stop'
        receipts[content_hash(body['messages'])] = receipt
        usage = receipt['response_json']['usage']
        input_tokens += usage['prompt_tokens']
        output_tokens += usage['completion_tokens']
        elapsed.append(receipt['elapsed_s'])
    rows = {}
    for case in cases:
        for condition, indexes in CONDITIONS.items():
            row = read(target / 'answers' / case['id'] / (condition + '.json'))
            receipt = receipts[row['input_sha256']]
            evidence = [case['evidence'][index] for index in indexes]
            user_input = {'question': case['question'], 'evidence': evidence}
            messages = receipt['request_json']['messages']
            assert messages[0]['content'] == protocol['spec']['system']
            assert messages[1]['content'] == json.dumps(user_input, ensure_ascii=False)
            assert receipt['response_json']['choices'][0]['message']['content'] == row['raw']
            parsed = json.loads(row['raw'])
            assert parsed['answer'] == row['answer']
            if 'first' in parsed:
                assert parsed == row['parsed']
                citations = sorted({parsed[key]['source'] for key in ('first', 'second')
                                    if parsed[key]['source'] and parsed[key]['fact']})
            else:
                citations = parsed['citations']
            assert citations == row['citations']
            assert set(citations) <= {frag['id'] for frag in evidence}
            assert row['cites_both'] == (set(citations) == {'E1', 'E2'})
            refused = norm(row['answer']) in {'', '证据不足', '信息不足', '无法判断', '无法确定'}
            assert row['refused'] == refused
            rows[case['id'], condition] = row
    assert len(ledger) == len(receipts) == len(rows) == 32
    return rows, {'id': target.name, 'receipts_verified': len(ledger), 'outputs_verified': len(rows),
                  'input_tokens': input_tokens, 'output_tokens': output_tokens,
                  'median_latency_s': round(median(elapsed), 3),
                  'total_request_elapsed_s': round(sum(elapsed), 3), 'paid_api_requests': 0}


def source_verification():
    preflight = read(REPORT / 'composition_preflight.json')
    assert preflight['draft_sha256'] == sha256(REPORT / 'composition_drafts.json')
    reserved = ROOT / 'data/reproduction_local/course_sources/e27bb21e219a136a3500a290/sources.json'
    assert preflight['excluded_sources_sha256']['reserved_validation'] == sha256(reserved)
    assert preflight['excluded_sources_sha256']['course_pilot'] == sha256(SOURCE)
    excluded = {(page['document_id'], page['page_start']) for page in read(SOURCE)}
    excluded |= {(page['document_id'], page['physical_page']) for page in read(reserved)}
    used = set()
    anchors = {}
    for record in preflight['anchors']:
        key = record['document_id'], record['physical_page']
        assert key not in excluded and key not in used
        used.add(key)
        path = ROOT / record['ocr_file']
        assert sha256(path) == record['ocr_file_sha256']
        page = next(page for page in read(path) if page['page'] == record['physical_page'])
        anchors.setdefault(record['case_id'], []).append((record, page['text']))
    for draft in read(REPORT / 'composition_drafts.json'):
        for (record, text), step in zip(anchors[draft['id']], draft['steps'], strict=True):
            assert text[record['start']:record['end']] == step['quote']
    return {'distinct_pages_verified': len(used), 'excluded_pages': len(excluded),
            'scope': 'physical-page disjointness and literal anchors; chapter and diagram overlap remain'}


def summarize(rows):
    per_case = {}
    for case_id in sorted(INCLUDED):
        trials = {}
        for condition in CONDITIONS:
            row = rows[case_id, condition]
            trials[condition] = {'match': matches(case_id, row['answer']),
                                 'cites_both': row['cites_both'], 'refused': row['refused']}
        per_case[case_id] = trials
    removed = [row for row in per_case.values()]
    return {
        'eligible_drafts': len(INCLUDED),
        'full_answer_match': sum(row['both']['match'] for row in removed),
        'full_match_and_cites_both': sum(row['both']['match'] and row['both']['cites_both'] for row in removed),
        'single_page_correct_answers': sum(row[condition]['match'] for row in removed
                                            for condition in ('first_only', 'second_only')),
        'empty_context_correct_answers': sum(row['empty']['match'] for row in removed),
        'deletion_or_empty_trials': len(removed) * 3,
        'deletion_or_empty_refusals': sum(row[condition]['refused'] for row in removed
                                         for condition in ('first_only', 'second_only', 'empty')),
        'full_match_without_correct_deletion': [
            case_id for case_id, row in per_case.items()
            if row['both']['match'] and row['both']['cites_both']
            and all(not row[condition]['match'] for condition in CONDITIONS if condition != 'both')],
        'full_match_and_all_deletions_refused': [
            case_id for case_id, row in per_case.items()
            if row['both']['match'] and row['both']['cites_both']
            and all(row[condition]['refused'] for condition in CONDITIONS if condition != 'both')],
        'per_case': per_case,
    }


def main():
    baseline, _, cases = freeze()
    candidate, _, candidate_cases = prepare()
    assert cases == candidate_cases
    sources = source_verification()
    original_rows, original_verification = verify(baseline, cases)
    candidate_rows, candidate_verification = verify(candidate, cases)
    result = {
        'scope': 'post-hoc development scoring; rules audited against actual outputs and frozen reference answers',
        'scoring_code_sha256': sha256(ROOT / 'research/course_composition_analysis.py'),
        'excluded_drafts': EXCLUDED, 'source_verification': sources,
        'baseline': summarize(original_rows), 'fact_reader': summarize(candidate_rows),
        'verification': {'baseline': original_verification, 'fact_reader': candidate_verification},
        'citation_interpretation': 'two cited page IDs measure coverage; semantic entailment is not verified by IDs alone',
        'updated_at': now(),
    }
    write_json(REPORT / 'composition_analysis.json', result)
    print(json.dumps({key: value for key, value in result.items() if key in
                      {'source_verification', 'verification'}}, ensure_ascii=False, indent=2))
    for method in ('baseline', 'fact_reader'):
        print(method, {key: value for key, value in result[method].items() if key != 'per_case'})


if __name__ == '__main__':
    main()
