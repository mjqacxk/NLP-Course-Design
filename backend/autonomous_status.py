"""Expose autonomous review provenance and local study progress, read-only."""

import json
import re


def read(path):
    return json.loads(path.read_text('utf-8')) if path.is_file() else {}


def inventory(root, question_id=None):
    protocol = read(root / 'research/local_study/protocol.json')
    if not protocol:
        return {'state': 'not_prepared', 'paid_api_requests': 0, 'questions': [], 'course': {}, 'dataset': {}, 'qa': {}}
    ident = protocol['id']
    if not re.fullmatch('[0-9a-f]{24}', ident):
        raise ValueError('Invalid autonomous study ID')
    folder = root / 'data/local_research' / ident
    if read(folder / 'protocol.json') != protocol:
        raise ValueError('Published and frozen autonomous protocols differ')
    dataset = read(folder / 'dataset_manifest.json')
    qa = read(folder / 'qa_summary.json')
    course = read(folder / 'course_review_summary.json')
    if not course:
        reviewed = [read(path) for path in (folder / 'course_review').glob('*.json')]
        course = {'total': len(reviewed), 'autonomous_approved': sum(row['review_status'] == 'autonomous_approved' for row in reviewed),
                  'revision_required': sum(row['review_status'] != 'autonomous_approved' for row in reviewed),
                  'questions': [{key: row[key] for key in ('id', 'question', 'review_status', 'issues')} for row in reviewed]}
    candidates = []
    for phase in ('validation', 'test'):
        path = folder / phase / 'questions.json'
        if path.is_file():
            ids = set(read(folder / phase / 'qa_ids.json'))
            candidates += [{key: row[key] for key in ('id', 'question', 'type')} | {'phase': phase}
                           for row in read(path) if row['id'] in ids]
    candidates += [{key: row[key] for key in ('id', 'question')} | {'phase': 'course', 'type': 'course'}
                   for row in course.get('questions', [])]
    selected, answers = None, []
    if question_id:
        found = next((row for row in candidates if row['id'] == question_id), None)
        if not found:
            raise ValueError('Question does not belong to autonomous review or local QA')
        if found['phase'] == 'course':
            normalized = folder / 'course_review_normalized' / (question_id + '.json')
            selected = read(normalized if normalized.is_file() else folder / 'course_review' / (question_id + '.json'))
        else:
            phase = found['phase']
            selected = next(q for q in read(folder / phase / 'questions.json') if q['id'] == question_id)
            selected = {**selected, 'reference': read(folder / phase / 'references.json')[question_id]}
            answers = [read(path) for path in (folder / phase / 'answers').glob(question_id + '-*.json')]
    return {'id': ident, 'state': 'complete' if qa.get('complete') and course.get('dataset_version') else 'prepared' if dataset else 'preparing',
            'review_policy': protocol['spec']['config']['review_policy'], 'model': protocol['spec']['runtime']['model'],
            'runtime_ready': (root / 'research/local_study/runtime_spec.json').is_file(),
            'dataset': dataset, 'qa': qa, 'course': course,
            'retrieval': read(folder / 'retrieval_summary.json'), 'questions': candidates,
            'selected': selected, 'answers': answers, 'paid_api_requests': 0, 'local_only': True,
            'local_requests': len(list((folder / 'requests').glob('*.json')))}
