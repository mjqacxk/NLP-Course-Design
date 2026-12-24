"""Local Chinese course functional transfer check; autonomous Silver, development only."""

import argparse
import json

from backend.config import ROOT
from research.chronology_study import STRONG_SYSTEM, read
from research.hotpot_model_pilot import now, write_json
from research.large_local_client import LocalStudyClient
from research.large_local_study import validate
from research.local_evidence import size
from research.local_qa_study import SYSTEM, parse
from research.paper_protocol import content_hash
from research.public_benchmark import sha256


def prepare(root, folder):
    validate(root, folder)
    prior = root / 'data/local_research/69a21e20f0e3b10924d90acd'
    summary = read(prior / 'course_review_summary.json')
    source = prior / 'course_datasets' / (summary['dataset_version'] + '.json')
    frozen = read(source)
    if content_hash(frozen) != summary['dataset_version'] or frozen['reference_quality'] != 'autonomous_silver':
        raise ValueError('Frozen autonomous course Silver identity differs')
    tasks = []
    for item in frozen['items']:
        evidence = []
        for index, original in enumerate(item['sources']):
            row = {'id': f'S{index}:0', 'title': original['document_id'], 'text': original['text'],
                   'document_id': original['document_id'], 'physical_page': original['physical_page'],
                   'source_url': original['url'], 'unit': 'original_pdf_physical_page_ocr'}
            if size(evidence + [row]) <= 900:
                evidence.append(row)
        tasks.append({'id': item['id'], 'question': item['question'], 'evidence': evidence,
                      'reference_answer': item['reference_answer'], 'reference_quality': 'autonomous_silver',
                      'all_reference_pages_supplied': len(evidence) == len(item['sources']), 'source_sha256': content_hash(item)})
    spec = {'parent_large_protocol_sha256': sha256(folder / 'protocol.json'), 'silver_dataset_sha256': sha256(source),
            'tasks_sha256': content_hash(tasks), 'code_sha256': sha256(root / 'research/large_course_check.py'),
            'primary_accuracy_denominator_modified': False, 'independent_test': False,
            'purpose': 'Chinese course functionality and citation identity; no human/semantic accuracy claim',
            'methods': ['original_reader', 'strong_reader']}
    path = folder / 'course/protocol.json'
    if path.exists():
        protocol = read(path)
        if protocol['spec'] != spec:
            raise ValueError('Course functional-check protocol changed')
    else:
        protocol = {'id': content_hash(spec), 'spec': spec, 'frozen_at': now()}
        write_json(path, protocol)
    write_json(folder / 'course/tasks.json', tasks)
    return tasks


def run(root, folder):
    tasks = prepare(root, folder)
    for task in tasks:
        client = LocalStudyClient(folder / 'inference/course' / task['id'], 'qwen3-4b-q4km', 8777)
        for method in ('original_reader', 'strong_reader'):
            path = folder / 'course/results' / (task['id'] + '-' + method + '.json')
            if path.exists():
                continue
            messages = [{'role': 'system', 'content': SYSTEM if method == 'original_reader' else STRONG_SYSTEM},
                        {'role': 'user', 'content': json.dumps({'question': task['question'], 'evidence': task['evidence']}, ensure_ascii=False)}]
            raw, receipt = client.invoke(messages)
            parsed, error = None, None
            try:
                parsed = parse(raw, task['evidence'])
            except (ValueError, TypeError) as exc:
                error = str(exc)
            write_json(path, {**task, 'method': method, 'parsed': parsed, 'parse_error': error,
                              'raw_answer': raw, 'receipt': str(receipt.relative_to(folder)), 'input_sha256': content_hash(messages),
                              'citation_identity_valid': parsed is not None, 'human_quality_reviewed': False, 'completed_at': now()})
    rows = [read(path) for path in (folder / 'course/results').glob('*.json')]
    report = {'id': folder.name, 'checked_at': now(), 'questions': len(tasks), 'completed_tasks': len(rows), 'planned_tasks': len(tasks) * 2,
              'complete': len(rows) == len(tasks) * 2, 'valid_format_and_citation_identity': sum(row['citation_identity_valid'] for row in rows),
              'all_pages_supplied_questions': sum(task['all_reference_pages_supplied'] for task in tasks),
              'reference_quality': 'autonomous_silver', 'independent_test': False, 'semantic_accuracy_computed': False,
              'paid_api_requests': 0, 'ordinary_public_primary_metrics_modified': False}
    write_json(folder / 'course/summary.json', report)
    write_json(root / 'research/large_study/course_check.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run'))
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
        parser.error('Exact larger study ID required')
    folder = ROOT / 'data/large_local_studies' / args.id
    if args.command == 'prepare':
        print(json.dumps({'course_questions': len(prepare(ROOT, folder)), 'new_model_requests': 0}))
    else:
        from research.stage5_experiments import run_lock
        with run_lock(folder):
            print(json.dumps(run(ROOT, folder), ensure_ascii=False))


if __name__ == '__main__':
    main()
