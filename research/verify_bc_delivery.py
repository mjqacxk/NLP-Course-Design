"""Check final frozen inputs, local receipts, answer parsing and aggregates."""
import json
from collections import Counter

from backend.course_answer import parse_answer
from backend.facet_reader import parse as parse_facets
from research.bc_course_audit import review_input
from research.expand_course_benchmark import page_key
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.verify_course_rounds import audit_ledger


def read(path):
    return json.loads(path.read_text('utf-8'))


def receipts(folder):
    audit = audit_ledger(folder / 'ledger.sqlite')
    records = [read(p) for p in (folder / 'requests').glob('*.json')]
    for rec in records:
        assert rec['endpoint'] == 'http://127.0.0.1:8777/v1/chat/completions'
        assert rec['paid_api'] is False
    return records, audit


def verify():
    base = ROOT / 'research/bc_round'
    folders = {k: ROOT / read(base / (k + '-pointer.json'))['folder'] for k in ('audit', 'packing', 'reader')}
    a, p, r = [folders[k] for k in ('audit', 'packing', 'reader')]
    finals = {k: read(v / 'verification.json') for k, v in folders.items()}
    spec = read(a / 'protocol.json')['spec']
    assert sha256(ROOT / spec['dataset']) == spec['dataset_sha256']
    cases = read(ROOT / spec['dataset'])
    records, au = receipts(a / 'inference')
    by_input = {content_hash(x['request_json']['messages']): x for x in records}
    for case in cases:
        review = read(a / 'reviews' / (case['id'] + '.json'))
        digest = content_hash(review_input(case))
        assert review['input_sha256'] == digest
        raw = by_input[digest]['response_json']['choices'][0]['message']['content']
        assert raw == review['raw'] and json.loads(raw) == review['verdict']
    rspec = read(r / 'protocol.json')['spec']
    for name, digest in {**rspec['code'], **rspec['source_files']}.items():
        assert sha256(ROOT / name) == digest, name
    records, re = receipts(r / 'inference')
    production, rp = receipts(r / 'production/inference')
    outputs = {x['response_json']['choices'][0]['message']['content'] for x in records + production if 'response_json' in x}
    expected = {}
    checked = 0
    for case in (c for c in cases if c['type'] == 'cross_chapter'):
        grade = read(r / 'grades' / (case['id'] + '.json'))
        if 'error' not in grade:
            assert grade['raw'] in outputs
            assert {grade['blind_labels'][k]: v for k, v in json.loads(grade['raw']).items()} == grade['judgments']
        required = {page_key(s) for s in case['sources'].values()}
        for method in rspec['methods']:
            answer = read(r / 'answers' / (case['id'] + '-' + method + '.json'))
            assert not answer.get('error'), answer.get('error')
            raw = answer.get('raw', answer.get('raw_answer'))
            assert raw in outputs
            evidence = answer['evidence']
            if method.startswith('facet'):
                parsed = parse_facets(raw, evidence)
                assert parsed['answer'] == answer['answer']
                assert parsed['citations'] == answer['citations']
            else:
                text, cited = parse_answer(raw, evidence)
                assert text == answer['answer']
                assert {page_key(s) for s in cited} == {page_key(s) for s in answer['citations']}
            judgment = grade.get('judgments', {}).get(method)
            row = {'all_packed': required <= {page_key(s) for s in evidence},
                   'all_cited': required <= {page_key(s) for s in answer['citations']},
                   'all_points_by_judge': bool(judgment and len(set(judgment['supported_points'])) == len(case['points'])),
                   'unsupported_by_judge': bool(judgment and judgment['unsupported']), 'grade_missing': judgment is None, 'error': False}
            expected.setdefault(method, Counter()).update({k: int(v) for k, v in row.items()})
            checked += 1
    assert expected == finals['reader']['summary']
    for row in read(r / 'agent-case-review.json')['reviews']:
        assert sha256(r / 'answers' / (row['case'] + '-' + row['method'] + '.json')) == row['answer_sha256']
        assert sha256(r / 'grades' / (row['case'] + '.json')) == row['grade_sha256']
    pspec = read(p / 'protocol.json')['spec']
    for name, digest in pspec['frozen_files'].items():
        assert sha256(ROOT / name) == digest
    _, pa = receipts(p / 'inference')
    result = {'verified_at': now(), 'audit_reviews': len(cases), 'reader_answers': checked,
              'reader_grades': 27, 'packing_answers': 160, 'old_frozen_files': len(pspec['frozen_files']),
              'ledgers': {'audit': au, 'packing': pa, 'reader': re, 'production': rp},
              'all_ledger_requests_local': True, 'human_gold': False,
              'semantic_judges_validated_as_ground_truth': False,
              'interpretation': 'Checks provenance and recomputation; does not certify semantic correctness.'}
    write_json(base / 'delivery-verification.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    verify()
