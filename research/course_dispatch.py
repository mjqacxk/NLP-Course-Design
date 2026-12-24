"""Read-only staged course transfer dispatch; label shortages remain explicit."""

import argparse
import json
from pathlib import Path

from research.confirmation_data import require_validation
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def read(path):
    return json.loads(path.read_text('utf-8-sig')) if path.exists() else {}


def plan(root=ROOT):
    root = Path(root)
    completion = root / 'research/completion'
    result = {'action': None, 'complete': False, 'human_gold': False, 'paid_api_requests': 0, 'checked_at': now()}
    try:
        require_validation(root)
    except ValueError as error:
        return {**result, 'state': 'waiting_for_validation', 'reason': str(error)}
    if not (completion / 'independent_confirmation_protocol.json').exists():
        return {**result, 'state': 'waiting_for_selected_candidate'}

    def ready(command, limit):
        return {**result, 'state': 'ready', 'action': {'command': command, 'limit': limit}}

    pointer = read(completion / 'course_review_pointer.json')
    if not pointer:
        return ready('prepare_labels', 1)
    labels = root / pointer['folder']
    protocol = read(labels / 'protocol.json')
    if any(sha256(root / name) != digest for name, digest in protocol['spec']['code_sha256'].items()):
        raise ValueError('Course drafting implementation changed after preparation')
    revision = read(completion / 'course_label_revision_required.json')
    if revision.get('study_id') == pointer['id']:
        return {**result, 'state': 'label_revision_required', 'reason': revision['reason'], 'other_research_work_may_continue': True}
    if not (labels / 'dataset.json').exists():
        tasks = read(labels / 'tasks.json')
        expected = {t['id'] + '.json' for t in tasks}
        actual = {p.name for p in (labels / 'drafts').glob('*.json')}
        if not actual <= expected:
            raise ValueError('Unplanned course-label outcomes must not be ignored')
        if actual != expected:
            return ready('drafts', 8)
        expected_reviews = {task['id'] + '-' + role + '.json' for task in tasks
            if task['category'] != 'scope_refusal' and read(labels / 'drafts' / (task['id'] + '.json')).get('validated')
            for role in ('direct', 'adversarial')}
        actual_reviews = {p.name for p in (labels / 'reviews').glob('*.json')}
        if not actual_reviews <= expected_reviews:
            raise ValueError('Unplanned course critic outcomes must not be ignored')
        return ready('reviews', 16) if actual_reviews != expected_reviews else ready('freeze_labels', 1)
    pointer = read(completion / 'confirmation_course_silver_study_pointer.json')
    if not pointer:
        return ready('prepare_index', 1)
    folder = root / pointer['folder']
    spec = read(folder / 'protocol.json')['spec']
    documents = read(folder / 'documents.json')
    for phase in ('dense', 'graph'):
        expected = {doc['document_id'] + '.json' for doc in documents}
        actual = {p.name for p in (folder / (phase + '_done')).glob('*.json')}
        if not actual <= expected:
            raise ValueError('An unplanned course index checkpoint was found')
        if actual != expected:
            return ready(phase, 16 if phase == 'dense' else 8)
    if not (folder / 'graph_quality.json').exists():
        return ready('graph', 1)
    expected = {q['id'] + '-' + method + '.json' for q in read(folder / 'questions.json') for method in spec['methods']}
    actual = {p.name for p in (folder / 'primary').glob('*.json')}
    if not actual <= expected:
        raise ValueError('Unplanned course answer outcomes must not be ignored')
    if actual != expected:
        return ready('primary', 90)
    grade_expected = {name[:-5] + '-' + role + '.json' for name in expected for role in ('direct', 'adversarial')}
    grade_actual = {p.name for p in (folder / 'grades').glob('*.json')}
    if not grade_actual <= grade_expected:
        raise ValueError('Unplanned course grading outcomes must not be ignored')
    if grade_actual != grade_expected:
        return ready('grades', 32)
    analysis = read(folder / 'course_analysis.json')
    if not analysis.get('complete'):
        return ready('analyze', 1)
    if any(sha256(folder / name) != digest for name, digest in analysis['verified_raw_result_sha256'].items()):
        raise ValueError('Course results changed after their independent reconstruction')
    return {**result, 'state': 'course_transfer_grid_recorded', 'complete': True,
            'independent_cross_domain_effect_confirmed': False, 'grade_scope': spec['grading_scope']}


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    value = plan()
    value['source_sha256'] = sha256(Path(__file__))
    write_json(ROOT / 'research/completion/course_dispatch_status.json', value)
    print(json.dumps(value, ensure_ascii=False))
