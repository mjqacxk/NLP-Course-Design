"""Freeze the course Silver catalog, retaining each review route and exposure history."""
import json
from datetime import datetime, timezone

from backend.course_text_index import CourseTextIndex, index_folder, read_json
from research.course_rounds import frozen
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def build():
    parent, spec, _ = frozen()
    index = CourseTextIndex(index_folder(ROOT, spec['index']))
    source_map = {(r['document_id'], r['page_start']): r for r in index.sources}
    unit = parent / 'unit_bank' / read_json(parent / 'unit-bank-pointer.json')['id']
    records = []
    for row in read_json(parent / 'bank.json') + read_json(unit / 'bank.json'):
        if row['eligible']:
            records.append({**row, 'review_route': 'literal_guard_and_same_model_critic', 'reviewer': 'autonomous',
                            'review_status': 'autonomous_approved', 'human_gold': False})
    old_id = read_json(ROOT / 'research/local_study/protocol.json')['id']
    old_folder = ROOT / 'data/local_research' / old_id
    for path in sorted((old_folder / 'course_review_normalized').glob('*.json')):
        old = read_json(path)
        if old['review_status'] != 'autonomous_approved':
            continue
        sources = {f'S{i+1}': source_map[(s['document_id'], s['physical_page'])] for i, s in enumerate(old['sources'])}
        records.append({'id': 'historical-' + old['id'], 'question': old['question'], 'answer': old['reference_answer'],
            'type': old['category'], 'split': 'development', 'sources': sources, 'points': old['scoring_points'],
            'label': 'autonomous_silver', 'review_route': 'historical_two_same_model_critics', 'reviewed_at': old['reviewed_at'],
            'reviewer': 'autonomous', 'review_status': 'autonomous_approved', 'human_gold': False,
            'historical_record_sha256': sha256(path), 'previously_exposed': True})
    pilot = ROOT / 'research/full_course_answer/ade2e62995a031612998c95d'
    for q in read_json(pilot / 'questions.json'):
        if q['refusal']:
            continue
        value = read_json(pilot / 'answers' / (q['id'] + '.json'))
        records.append({'id': 'engineering-' + q['id'], 'question': q['question'], 'answer': value['answer'],
            'type': 'definition', 'split': 'development', 'sources': {'S1': q['reference']},
            'points': [{'alternatives': p, 'source': 'S1'} for p in q['points']], 'label': 'autonomous_silver',
            'review_route': 'previous_engineering_text_inspection', 'review_status': 'autonomous_approved',
            'reviewer': 'autonomous', 'human_gold': False, 'previously_exposed': True})
    unique, seen = [], set()
    for row in records:
        key = ''.join(row['question'].casefold().split()).strip('？?。')
        if key in seen:
            continue
        seen.add(key)
        row.setdefault('reviewed_at', datetime.fromtimestamp((unit / 'bank.json').stat().st_mtime, timezone.utc).isoformat())
        row['evidence_versions'] = {key: {name: source[name] for name in ('document_id', 'document_sha256', 'page_start', 'page_end')}
                                    for key, source in row['sources'].items()}
        unique.append(row)
    ident = content_hash(unique)[:24]
    target = parent / 'catalog' / ident
    write_json(target / 'dataset.json', unique)
    from collections import Counter
    manifest = {'id': ident, 'n': len(unique), 'label': 'autonomous_silver', 'human_gold': 0,
        'new_candidates': 240, 'new_eligible_before_deduplication': 87,
        'types': dict(Counter(r['type'] for r in unique)), 'splits': dict(Counter(r['split'] for r in unique)),
        'review_routes': dict(Counter(r['review_route'] for r in unique)), 'dataset_sha256': sha256(target / 'dataset.json'),
        'at': now(), 'scope': 'Historical items stay development. Separate confirmation study uses only the new eligible cohort.'}
    write_json(target / 'manifest.json', manifest)
    write_json(parent / 'catalog-pointer.json', {'id': ident})
    print(json.dumps(manifest, ensure_ascii=False))
    return target


if __name__ == '__main__':
    build()
