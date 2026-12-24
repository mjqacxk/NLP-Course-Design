"""Read independent selector studies and course replays without network/model calls."""

import json
import re


def read(path):
    return json.loads(path.read_text('utf-8')) if path.is_file() else {}


def inventory(root, question_id=None):
    study = read(root / 'research/evidence_selection/status.json')
    protocol = read(root / 'research/evidence_selection/protocol.json')
    replay = read(root / 'research/evidence_selection/course_replay.json')
    result = {'state': study.get('state', 'prepared' if protocol else 'not_prepared'), 'study': study,
              'protocol_id': protocol.get('id'), 'course_replay': {'summary': replay.get('summary', {}),
                  'new_model_requests': replay.get('new_model_requests', 0), 'independent_validation': False},
              'cases': [], 'selected': None, 'model_requests': 0, 'course_gold_modified': False}
    ident = study.get('protocol_id')
    if not ident:
        return result
    if not re.fullmatch('[0-9a-f]{24}', ident):
        raise ValueError('Invalid study identity')
    folder = root / 'data/evidence_selection' / ident
    raw = folder / 'external_validation/raw.jsonl'
    records = [json.loads(line) for line in raw.read_text('utf-8').splitlines()] if raw.is_file() else []
    candidate, comparator = 'facet_bridge', 'exact_title'
    for row in records:
        delta = (row['metrics'][candidate]['joint_supporting_paragraph_hit_at_2']
                 - row['metrics'][comparator]['joint_supporting_paragraph_hit_at_2'])
        if delta:
            result['cases'].append({'id': row['id'], 'question': row['question'], 'delta': delta, 'type': row['type']})
    if question_id:
        selected = next((row for row in records if row['id'] == question_id), None)
        if selected is None:
            raise ValueError('Question is not in the external validation set')
        inputs = read(folder / 'external_validation/inputs.json')
        source = next(row for row in inputs if row['id'] == question_id)
        result['selected'] = {'raw': selected, 'documents': source['documents']}
    return result
