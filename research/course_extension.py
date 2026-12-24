"""Publish source-bound 120-question Silver data and a separate new cohort."""

import csv
import json
import shutil
from collections import Counter
from difflib import SequenceMatcher
from fractions import Fraction
from math import prod

from backend.course_text_index import CourseTextIndex, index_folder, read_json
from backend.source_focus import normalized_positions
from research.course_benchmark_supplement import grouped, validate_rows
from research.course_extension_cases import CASES
from research.course_facet_retrieval import FIRST_RELEASE
from research.course_rounds import frozen
from research.expand_course_benchmark import canonical, load, page_key, similar, source_records
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


VISUAL_SOURCE = '7872a517bd83485f83f9e41b'


def locate(text, first, last):
    normalized, offsets = normalized_positions(text)
    start = normalized.find(normalized_positions(first)[0])
    ending = normalized_positions(last)[0]
    end = normalized.find(ending, max(start, 0))
    if start < 0 or end < start:
        raise ValueError(f'Missing evidence anchors: {first!r} → {last!r}')
    start = offsets[start]
    end = offsets[end + len(ending) - 1] + 1
    return {'start': start, 'end': end, 'text': text[start:end]}


def arithmetic(row):
    values = list(map(Fraction, row['inputs']))
    operations = {
        'subtract': lambda: values[0] - values[1],
        'multiply': lambda: prod(values),
        'mean': lambda: sum(values) / len(values),
        'divide': lambda: values[0] / values[1],
        'lstm': lambda: 4 * values[0] * sum(values),
    }
    if operations[row['op']]() != Fraction(row['expected']):
        raise ValueError('Reference arithmetic differs from exact arithmetic')


def append_row(item, sources, blocked, neighbors, fingerprints, past_fingerprints):
    evidence, points = {}, []
    for lecture, page, first, last, claim in item['anchors']:
        source = sources[lecture, page]
        key = page_key(source)
        if key in blocked:
            raise ValueError(f'Reference page was already used: {lecture}:{page}')
        if any(similar(fingerprints[key], previous, .70) for previous in past_fingerprints):
            raise ValueError(f'Page is a near copy of older evaluation evidence: {lecture}:{page}')
        tag = f'P{len(evidence) + 1}'
        span = locate(source['text'], first, last)
        evidence[tag] = source
        points.append({'source': tag, 'claim': claim, 'quote': span['text'], 'span': span})
    pages = {page_key(s) for s in evidence.values()}
    row = {k: v for k, v in item.items() if k != 'anchors'}
    if row['type'] == 'cross_chapter' and len({s['document_id'] for s in evidence.values()}) < 2:
        row['type'] = 'comparison'
    if row['numeric']:
        arithmetic(row['numeric'])
    row.update(scope='new_course', evaluation_cohort='extension_holdout', label='autonomous_silver',
               human_gold=False, sources=evidence, points=points,
               multi_hop_candidate=bool(row.get('bridge')), reviewed_at='2026-11-08',
               review_route='agent_read_of_frozen_source_and_exact_span_check',
               independence='new_page_adjacent_to_prior_evidence' if pages & neighbors else 'new_page_with_neighbor_exclusion')
    return grouped(row)


def build():
    root, spec, _ = load()
    initial = root / 'releases' / FIRST_RELEASE
    first = read_json(initial / 'expanded-course-silver.json')
    prior_manifest = read_json(initial / 'manifest.json')
    for name, digest in prior_manifest['files_sha256'].items():
        if sha256(initial / name) != digest:
            raise ValueError(f'Prior release changed: {name}')
    index = CourseTextIndex(index_folder(ROOT, spec['index']))
    rounds, _, groups = frozen()
    _, exposed, _, fingerprints, old_catalog, _ = source_records(rounds, groups, index.sources)
    blocked = exposed | {page_key(s) for row in first for s in row['sources'].values()}
    neighbors = {(doc, page + shift) for doc, page in blocked for shift in (-1, 1)}
    past_fingerprints = [fingerprints[key] for key in blocked if key in fingerprints and len(fingerprints[key]) >= 70]
    sources = {(int(s['name'].split()[0][3:]), s['page_start']): s for s in index.sources}
    old_questions = [canonical(row['question']) for row in old_catalog + first]
    new, errors = [], []
    for item in CASES:
        try:
            key = canonical(item['question'])
            if any(key == old or (abs(len(key) - len(old)) <= 12 and SequenceMatcher(None, key, old).ratio() >= .87)
                   for old in old_questions):
                raise ValueError('Duplicate or near-duplicate wording')
            row = append_row(item, sources, blocked, neighbors, fingerprints, past_fingerprints)
            new.append(row)
            old_questions.append(key)
        except (ValueError, KeyError) as error:
            errors.append({'id': item['id'], 'reason': str(error)})
    if len(first) != 67 or len(new) != 53 or errors:
        print(json.dumps({'first': len(first), 'valid_extension': len(new), 'rejected': errors}, ensure_ascii=False))
        raise ValueError('Need 53 valid new questions')
    reviewed_previews = {}
    for row in new:
        if not row['numeric']:
            continue
        img = root / 'extension_previews' / VISUAL_SOURCE / f"{row['id']}.png"
        name = f"visual-sources/{img.name}"
        reviewed_previews[name] = img
        row['image'] = name
        row['image_sha256'] = sha256(img)
        row['ocr_only_comparison'] = row['id'] != 'extension-loss-sum'
        row['visual_review'] = 'Read rendered original PDF page. Numerical value was checked with exact arithmetic.'
        if not row['ocr_only_comparison']:
            row['vision_note'] = 'OCR omitted 1/T. Original image provides the normalization factor.'
    together = [*first, *new]
    hashes = validate_rows(together, {page_key(s): s for s in index.sources})
    package = {'prior_release': FIRST_RELEASE, 'prior_manifest_sha256': sha256(initial / 'manifest.json'),
               'source_index': index.id, 'old_exposed_page_count': len(blocked), 'new_questions_sha256': content_hash(new),
               'code_sha256': {name: sha256(ROOT / name) for name in ('research/course_extension.py', 'research/course_extension_cases.py')}}
    target = root / 'extension' / content_hash(package)[:24]
    if not (target / 'manifest.json').exists():
        write_json(target / 'holdout-questions.json', new)
        write_json(target / 'expanded-course-silver.json', together)
        write_json(target / 'questions-only.json', [{'id': row['id'], 'question': row['question']} for row in new])
        for name in ('graph40-evaluation.json', 'refusal-controls.json', *[r['image'] for r in first if r.get('image')]):
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(initial / name, dest)
        for name, path in reviewed_previews.items():
            dest = target / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
        with (target / 'review.tsv').open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.writer(stream, delimiter='\t')
            writer.writerow(('题号', '子集', '题型', '题目', '参考答案', '得分点', '来源', '原图'))
            for row in together:
                writer.writerow((row['id'], row.get('evaluation_cohort', 'first_release'), row['type'], row['question'],
                                 row['answer'], ' | '.join(p['claim'] for p in row['points']),
                                 ' | '.join(f"{s['name']} PDF {s['page_start']}" for s in row['sources'].values()),
                                 row.get('image', '')))
        manifest = {'id': target.name, 'package': package, 'first': len(first), 'holdout': len(new), 'n': len(together),
                    'holdout_types': dict(Counter(row['type'] for row in new)),
                    'all_types': dict(Counter(row['type'] for row in together)),
                    'holdout_distinct_pages': len({page_key(s) for r in new for s in r['sources'].values()}),
                    'holdout_distinct_pdfs': len({s['document_id'] for r in new for s in r['sources'].values()}),
                    'holdout_bridge_candidates': sum(r['multi_hop_candidate'] for r in new),
                    'holdout_adjacency': dict(Counter(row['independence'] for row in new)),
                    'holdout_source_families': len({family for row in new for family in row['source_families']}),
                    'pdf_hashes_verified': hashes, 'files_sha256': {p.relative_to(target).as_posix(): sha256(p)
                        for p in target.rglob('*') if p.is_file()}, 'human_gold': 0, 'frozen_at': now()}
        write_json(target / 'manifest.json', manifest)
    manifest = read_json(target / 'manifest.json')
    if any(sha256(target / name) != digest for name, digest in manifest['files_sha256'].items()):
        raise ValueError('Frozen extension file changed')
    write_json(root / 'extension-pointer.json', {'id': target.name, 'manifest_sha256': sha256(target / 'manifest.json')})
    print(json.dumps({k: v for k, v in manifest.items() if k not in ('package', 'files_sha256', 'pdf_hashes_verified')},
                     ensure_ascii=False))
    return target


if __name__ == '__main__':
    build()
