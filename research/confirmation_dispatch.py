"""Read-only next-component planning for the gated independent experiments."""

import argparse
import json
from pathlib import Path

from research.confirmation_data import require_validation
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def read(path):
    return json.loads(path.read_text('utf-8-sig')) if path.exists() else {}


def analysis_complete(folder, role, expected):
    value = read(folder / (role + '_analysis.json'))
    if not value.get('complete'):
        return False
    hashes = value.get('raw_result_hashes', {})
    if set(hashes) != expected or any(sha256(folder / role / name) != digest for name, digest in hashes.items()):
        raise ValueError('Independent outcomes changed after their offline reconstruction')
    return True


def plan(root=ROOT, *, allow_secondary=False):
    root = Path(root)
    result = {'action': None, 'complete': False, 'paid_api_requests': 0, 'model_requests': 0,
              'course_transfer_still_required': True, 'checked_at': now()}
    try:
        require_validation(root)
    except ValueError as error:
        return {**result, 'state': 'waiting_for_complete_validation', 'reason': str(error)}
    completion = root / 'research/completion'
    if not (completion / 'independent_confirmation_protocol.json').exists():
        return {**result, 'state': 'ready', 'action': {'command': 'freeze_candidate', 'source': 'hotpotqa', 'limit': 1}}
    studies = []
    for source in ('hotpotqa', '2wikimultihopqa'):
        pointer = read(completion / ('confirmation_' + source + '_pointer.json'))
        cohort = root / pointer['folder'] if pointer else None
        if not cohort or not (cohort / 'dataset.json').exists():
            return {**result, 'state': 'ready', 'action': {'command': 'acquire', 'source': source, 'limit': 32}}
        pointer = read(completion / ('confirmation_' + source + '_study_pointer.json'))
        if not pointer:
            return {**result, 'state': 'ready', 'action': {'command': 'prepare', 'source': source, 'limit': 1}}
        folder = root / pointer['folder']
        spec = read(folder / 'protocol.json')['spec']
        for phase in ('dense', 'graph'):
            if len(list((folder / (phase + '_done')).glob('*.json'))) < len(read(folder / 'documents.json')):
                return {**result, 'state': 'ready', 'action': {'command': phase, 'source': source, 'limit': 16 if phase == 'dense' else 8}}
        if not (folder / 'graph_quality.json').exists():
            return {**result, 'state': 'ready', 'action': {'command': 'graph', 'source': source, 'limit': 1}}
        expected = {q['id'] + '-' + method + '.json' for q in read(folder / 'questions.json') for method in spec['methods']}
        actual = {p.name for p in (folder / 'primary').glob('*.json')}
        if not actual <= expected:
            raise ValueError('Unplanned independent outcomes must be reconciled')
        if actual != expected:
            return {**result, 'state': 'ready', 'action': {'command': 'primary', 'source': source, 'limit': 90}}
        if not analysis_complete(folder, 'primary', expected):
            return {**result, 'state': 'ready', 'action': {'command': 'analyze', 'source': source, 'limit': 1}}
        studies.append((source, folder, spec))
    for source, folder, spec in studies:
        expected = {ident + '-' + method + '.json' for ident in spec['secondary_subset_ids'] for method in spec['methods']}
        actual = {p.name for p in (folder / 'secondary').glob('*.json')}
        if not actual <= expected:
            raise ValueError('Unplanned second-reader outcomes must be reconciled')
        if actual != expected:
            if not allow_secondary:
                return {**result, 'state': 'waiting_for_other_primary_model_work', 'primary_cohorts_complete': True}
            return {**result, 'state': 'ready', 'action': {'command': 'secondary', 'source': source, 'limit': 90}}
        if expected and not analysis_complete(folder, 'secondary', expected):
            return {**result, 'state': 'ready', 'action': {'command': 'analyze_secondary', 'source': source, 'limit': 1}}
    return {**result, 'state': 'public_confirmation_workers_complete', 'complete': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-secondary', action='store_true')
    args = parser.parse_args()
    value = plan(allow_secondary=args.allow_secondary)
    value['source_sha256'] = sha256(Path(__file__))
    write_json(ROOT / 'research/completion/confirmation_dispatch_status.json', value)
    print(json.dumps(value, ensure_ascii=False))
