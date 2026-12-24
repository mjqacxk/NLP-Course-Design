"""Frozen course-reader regression with persisted answers and source-identity checks."""
import argparse
import asyncio
from collections import Counter
import json
from pathlib import Path
import re

from backend.atomic_io import write_json
from backend.config import ROOT
from backend.course_explanation import EXPLANATION_POLICY, IMPLEMENTATION_ID
from backend.course_parts import CoursePartsAnswerService
from backend.course_text_index import CourseTextService
from backend.parsing import digest
from backend.source_citations import audit_sources
from backend.source_focus import locate_excerpt
from backend.store import Store
from backend.teaching_provider import reader_profile


CODE = ('backend/course_explanation.py', 'backend/course_parts.py', 'backend/source_citations.py',
        'backend/source_focus.py', 'backend/course_reader.py', 'backend/course_ontology.py',
        'backend/text_baseline.py', 'backend/teaching_provider.py', 'backend/llm.py', 'backend/budget.py',
        'research/course_reader_regression.py')


def score(case, result):
    citations = result.get('citations', [])
    answer = re.sub(r'\[SOURCE[^\]]+\]', '', result['answer'])
    refusal = not citations and '证据不足' in answer
    expected = {(s['document_id'], s['page_start']) for s in case.get('sources', [])}
    cited = {(s['document_id'], s['page_start']) for s in citations}
    spans_valid = all(source.get('excerpt_kind') == 'answer_selected_span'
                      and locate_excerpt(source['text'], source['excerpt']) == {
                          'start': source['excerpt_start'], 'end': source['excerpt_end'], 'text': source['excerpt']}
                      for source in citations)
    patterns = case.get('required_patterns', [])
    required = all(re.search(pattern, answer, re.I) for pattern in patterns)
    forbidden = bool(case.get('forbidden_pattern') and re.search(case['forbidden_pattern'], answer, re.I))
    return {'refusal': refusal, 'source_identity_valid': bool(citations) and audit_sources(result['answer'], citations)['valid_source_identity'],
            'spans_valid': bool(citations) and spans_valid, 'required_terms_present': required,
            'forbidden_term_present': forbidden, 'reference_pages_all_cited': bool(expected) and expected <= cited,
            'proxy_pass': refusal if case['kind'] == 'refusal' else bool(citations) and required and not forbidden}


async def run(dataset, target, baseline, workspace=None):
    data = json.loads(dataset.read_text('utf-8'))
    target.mkdir(parents=True, exist_ok=True)
    inputs = {name: digest(ROOT / name) for name in CODE}
    profile = reader_profile(ROOT)
    protocol = {'dataset_sha256': digest(dataset), 'policy': EXPLANATION_POLICY, 'implementation_id': IMPLEMENTATION_ID,
                'source_sha256': inputs, 'questions': len(data['cases']), 'scope': data['scope'],
                **profile, 'independent_test': False, 'human_gold': False}
    if workspace:
        protocol['inference_workspace'] = str(workspace.resolve())
    protocol_path = target / 'protocol.json'
    if protocol_path.exists() and json.loads(protocol_path.read_text('utf-8')) != protocol:
        raise ValueError('Existing experiment inputs differ. Use a new result folder.')
    write_json(protocol_path, protocol)
    write_json(target / 'dataset.json', data)
    for name in CODE:
        saved = target / 'source' / name
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes((ROOT / name).read_bytes())
    service = CoursePartsAnswerService(ROOT, CourseTextService(
        ROOT, Store(ROOT / 'data'), enabled=True, lock=asyncio.Lock()), explain=True)
    baseline_rows = {}
    if baseline:
        old = json.loads(baseline.read_text('utf-8'))
        baseline_rows = {row['id']: row for row in old['rows']}
        write_json(target / 'baseline-input.json', old)
    rows = []
    for case in data['cases']:
        path = target / 'answers' / (case['id'] + '.json')
        if path.exists():
            value = json.loads(path.read_text('utf-8'))
        else:
            try:
                value = await service.query(case['question'], workspace=workspace or target / 'runtime')
            except Exception as error:
                value = {'error': str(error), 'answer': '', 'citations': []}
            write_json(path, value)
        record = {'id': case['id'], 'kind': case['kind'], 'question': case['question'], 'candidate': value,
                  'metrics': score(case, value)}
        old = baseline_rows.get(case['id'])
        if old:
            record['baseline'] = old['candidate'] if 'candidate' in old else old['methods']['v8']
            record['baseline_metrics'] = score(case, record['baseline'])
        rows.append(record)
        summary = {'complete': len(rows) == len(data['cases']), 'questions': len(data['cases']),
                   'completed': len(rows), 'policy': EXPLANATION_POLICY, 'implementation_id': IMPLEMENTATION_ID, **profile,
                   'scope': data['scope'], 'kinds': dict(Counter(row['kind'] for row in rows)),
                   'totals': {key: sum(row['metrics'][key] for row in rows) for key in record['metrics']},
                   'errors': sum('error' in row['candidate'] for row in rows), 'rows': rows}
        if baseline_rows:
            summary['baseline_totals'] = {
                key: sum(row.get('baseline_metrics', {}).get(key, False) for row in rows) for key in record['metrics']}
        write_json(target / 'results.json', summary)
        print(case['id'], record['metrics'], value.get('error', ''), flush=True)
    if any(digest(target / 'source' / name) != sha for name, sha in inputs.items()):
        raise ValueError('Frozen experiment source differs from its protocol')
    write_json(target / 'verification.json', {
        'complete': summary['complete'], 'results_sha256': digest(target / 'results.json'),
        'dataset_sha256': digest(target / 'dataset.json'), 'protocol_sha256': digest(protocol_path),
        'answers': {row['id']: digest(target / 'answers' / (row['id'] + '.json')) for row in rows}})
    print(json.dumps({key: value for key, value in summary.items() if key != 'rows'}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--baseline', type=Path)
    parser.add_argument('--workspace', type=Path, help='Reuse exact local request receipts; outputs remain separate.')
    args = parser.parse_args()
    asyncio.run(run(args.dataset, args.output, args.baseline, args.workspace))


if __name__ == '__main__':
    main()
