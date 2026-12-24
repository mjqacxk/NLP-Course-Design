"""Frozen, page-disjoint original course materials for prospective Silver work.

This prepares existing course sources only. Question generation and testing
remain gated by the final candidate freeze; no model client is imported here.
"""

import argparse
import hashlib
import itertools
import json
import re
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import tiktoken

from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.validation_normalization import canonical_text

SEED = 'new-course-silver-page-sampling-20261107-v1'
TYPES = ('definition', 'principle', 'comparison', 'cross_chapter', 'multi_hop')
EXPOSURE_FILES = ('research/stage5/full891_candidates.jsonl', 'research/stage5/current40_candidates.jsonl',
                  'research/stage5/refusal_candidates.jsonl', 'research/stage6/materials.json',
                  'research/datasets/candidates.jsonl')
CODE = ('research/course_sources.py', 'research/validation_normalization.py', 'research/paper_protocol.py',
        'research/reproduction_io.py')


def read(path):
    return json.loads(Path(path).read_text('utf-8-sig'))


def text_sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def historical_exposure(root):
    pages, questions, files = set(), set(), {}
    for name in EXPOSURE_FILES:
        path = Path(root) / name
        if not path.exists():
            continue
        files[name] = sha256(path)
        value = ([json.loads(line) for line in path.read_text('utf-8-sig').splitlines() if line.strip()]
                 if path.suffix == '.jsonl' else read(path))
        values = value if isinstance(value, list) else value.get('items', [])
        for row in values:
            if row.get('question'):
                questions.add(row['question'])
            for evidence in row.get('gold_evidence', []) + row.get('candidate_evidence', []):
                doc, page = evidence.get('document_id'), evidence.get('page', evidence.get('page_start'))
                end = evidence.get('page_end', page)
                if doc and isinstance(page, int) and isinstance(end, int):
                    pages.update((doc, n) for n in range(page, end + 1))
        if isinstance(value, dict):
            pages.update((row['document_id'], row['page']) for row in value.get('scope_pages', []))
    return pages, sorted(questions), files


def eligible(text, encoder):
    value = text.strip()
    if len(value) < 120 or sum(value.count(c) for c in '\ufffd\u25a1\u25a0') > len(value) * .01:
        return False
    if len(re.findall(r'[\u4e00-\u9fff]', value)) < 30 and len(re.findall(r'[A-Za-z]{2,}', value)) < 35:
        return False
    return len(encoder.encode(canonical_text(value), disallowed_special=())) <= 900


def choose_pages(documents, rows, excluded, *, per_document=6, refusal_count=20):
    encoder = tiktoken.get_encoding('cl100k_base')
    selected, available, shortage = [], [], []
    for document in sorted(documents, key=lambda d: d['id']):
        candidates = [r for r in rows if r['document_id'] == document['id'] and (r['document_id'], r['page']) not in excluded
                      and eligible(r['text'], encoder)]
        ordered = sorted(candidates, key=lambda r: content_hash([SEED, 'source', r['document_id'], r['page']]))
        if len(ordered) < per_document:
            shortage.append({'document_id': document['id'], 'name': document['name'], 'available': len(ordered), 'required': per_document})
            continue
        chosen = []
        # Cover physical sections before deterministic fill; empty sections do
        # not lower the fixed per-document quota.
        for section in range(per_document):
            group = [r for r in ordered if min(per_document - 1, (r['page'] - 1) * per_document // document['page_count']) == section]
            if group:
                chosen.append(group[0])
        chosen.extend(r for r in ordered if r not in chosen)
        selected.extend(chosen[:per_document])
        available.extend(ordered)
    if shortage:
        raise ValueError('Insufficient new textual course pages; sampling quotas remain fixed: ' + json.dumps(shortage, ensure_ascii=False))
    keys = {(r['document_id'], r['page']) for r in selected}
    remaining = sorted((r for r in available if (r['document_id'], r['page']) not in keys),
                       key=lambda r: content_hash([SEED, 'scope-refusal', r['document_id'], r['page']]))
    refusal, used_docs = [], set()
    for row in remaining:
        if row['document_id'] not in used_docs:
            refusal.append(row)
            used_docs.add(row['document_id'])
    refusal.extend(r for r in remaining if r not in refusal)
    if len(refusal) < refusal_count:
        raise ValueError('Insufficient real held-out pages for the separate scope-refusal set')
    return selected, refusal[:refusal_count]


def draft_slots(sources, per_type=24):
    singles = sorted(sources, key=lambda r: content_hash([SEED, 'single', r['id']]))
    same, cross = [], []
    for left, right in itertools.combinations(singles, 2):
        (same if left['document_id'] == right['document_id'] else cross).append([left['id'], right['id']])
    pools = {'comparison': same, 'cross_chapter': cross, 'multi_hop': cross}
    result = []
    for kind in TYPES:
        pool = ([[r['id']] for r in singles] if kind in ('definition', 'principle') else pools[kind])
        pool = sorted(pool, key=lambda ids: content_hash([SEED, kind, ids]))
        if len(pool) < per_type:
            raise ValueError('Insufficient independent source combinations for fixed draft slots')
        for index, ids in enumerate(pool[:per_type]):
            result.append({'id': f'course-{kind}-{index:03}', 'category': kind, 'source_ids': ids,
                           'category_requires_dual_review': True, 'sampling_uses_algorithm_scores': False})
    return result


def prepare(root=ROOT):
    root = Path(root)
    blocked, questions, files = historical_exposure(root)
    with closing(sqlite3.connect((root / 'data/catalog.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        documents = [dict(row) for row in db.execute("SELECT id,name,path,sha256,page_count FROM documents WHERE removed=0 AND format='.pdf' ORDER BY id")]
        rows = [dict(row) for row in db.execute('SELECT document_id,page,title,text FROM pages ORDER BY document_id,page')]
        blocked.update((row[0], row[1]) for row in db.execute("SELECT document_id,page_start FROM chunk_sources WHERE index_id='88cd4d771166d7de'"))
    if len(documents) != 12 or sum(doc['page_count'] for doc in documents) != 891:
        raise ValueError('The original12-PDF891-page course inventory differs')
    by_doc = {d['id']: d for d in documents}
    for doc in documents:
        if sha256(Path(doc['path'])) != doc['sha256']:
            raise ValueError('An original course PDF changed')
    positives, refusals = choose_pages(documents, rows, blocked)

    def convert(row):
        doc = by_doc[row['document_id']]
        return {'id': f"course-{row['document_id']}-p{row['page']}", 'document_id': row['document_id'],
                'physical_page': row['page'], 'document_name': doc['name'], 'pdf_sha256': doc['sha256'],
                'pdf_path': doc['path'], 'title': f"{doc['name']} · PDF物理第{row['page']}页", 'text': row['text'],
                'ocr_sha256': text_sha(row['text']), 'sentences': row['text'].splitlines(), 'evidence_unit': 'original OCR line, not publisher sentence',
                'pdf_url': f"/api/documents/{doc['id']}/file#page={row['page']}",
                'image_url': f"/api/documents/{doc['id']}/pages/{row['page']}/image"}

    sources, withheld = [convert(row) for row in positives], [convert(row) for row in refusals]
    slots = draft_slots(sources)
    spec = {'scope': 'prospective Chinese course source materials; no questions generated, no Gold or achieved transfer result',
            'seed': SEED, 'knowledge_base_pages': 72, 'documents': 12, 'per_document_pages': 6,
            'planned_answerable_silver': 50, 'answerable_type_quotas': dict.fromkeys(TYPES, 10), 'drafts_per_type': 24,
            'maximum_answerable_drafts': 120, 'separate_scope_refusal_questions': 20,
            'scope_refusal_definition': 'Question requires a specific real PDF physical page that is absent from the frozen72-page graph; not a general unknowability claim',
            'eligibility': {'min_characters': 120, 'minimum_han': 30, 'or_minimum_english_words': 35,
                            'max_bad_glyph_fraction': .01, 'max_cl100k_text_tokens': 900},
            'source_isolation_unit': 'PDF physical page; shared parent lecture titles remain domain context, not an unseen-document claim',
            'excluded_prior_evidence_pages': sorted([list(pair) for pair in blocked]), 'prior_exposure_files': files,
            'prior_questions_sha256': content_hash(questions), 'sources_sha256': content_hash(sources),
            'withheld_sources_sha256': content_hash(withheld), 'draft_slots_sha256': content_hash(slots),
            'code_sha256': {name: sha256(root / name) for name in CODE}, 'no_cloud_vectors_reused': True,
            'source_review_not_human_gold': True, 'figures_and_formulas_need_separate_original_image_verification': True,
            'sampling_reads_model_outcomes': False, 'paid_api_request_cap': 0}
    ident = content_hash(spec)[:24]
    pointer = root / 'research/completion/course_source_pointer.json'
    if pointer.exists() and read(pointer)['id'] != ident:
        raise ValueError('A prepared course source plan cannot silently reset its code, sources or sampling policy')
    folder = root / 'data/reproduction_local/course_sources' / ident
    if (folder / 'protocol.json').exists():
        if read(folder / 'protocol.json')['spec'] != spec:
            raise ValueError('Frozen course sampling plan changed')
        for name, value in [('sources.json', sources), ('withheld_sources.json', withheld), ('draft_slots.json', slots), ('historical_questions.json', questions)]:
            if read(folder / name) != value:
                raise ValueError('Frozen course source material changed')
    else:
        write_json(folder / 'protocol.json', {'id': ident, 'spec': spec, 'frozen_at': now()})
        for name, value in [('sources.json', sources), ('withheld_sources.json', withheld), ('draft_slots.json', slots), ('historical_questions.json', questions)]:
            write_json(folder / name, value)
        for name in CODE:
            target = folder / 'source_original' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((root / name).read_bytes())
    write_json(pointer, {'id': ident, 'folder': folder.relative_to(root).as_posix()})
    status = {'id': ident, 'state': 'source_materials_prepared_not_gold', 'knowledge_base_pages': len(sources),
              'course_documents': len(documents), 'withheld_scope_refusal_pages': len(withheld), 'answerable_draft_slots': len(slots),
              'questions_generated_by_this_module': 0, 'ordinary_accuracy_denominator': 0,
              'excluded_prior_pages': len(blocked), 'historical_questions': len(questions),
              'source_isolation': 'No selected or withheld physical page occurs in prior evidence/40-page index',
              'human_gold': False, 'new_model_requests': 0, 'paid_api_requests': 0, 'checked_at': now()}
    write_json(folder / 'status.json', status)
    write_json(root / 'research/completion/course_source_status.json', status)
    return folder, spec


def render(root=ROOT, *, limit=6):
    if limit < 1:
        raise ValueError('Use a positive bounded number of new page previews')
    folder, _ = prepare(root)
    tool = shutil.which('pdftoppm')
    if not tool:
        raise ValueError('Poppler pdftoppm is required for original-page previews')
    inputs = read(folder / 'sources.json') + read(folder / 'withheld_sources.json')
    count = 0
    for row in inputs:
        output = folder / 'previews' / (row['id'] + '.png')
        metadata = output.with_suffix('.json')
        if output.exists():
            if not metadata.exists() or read(metadata)['image_sha256'] != sha256(output):
                raise ValueError('An original course page preview changed')
            continue
        output.parent.mkdir(parents=True, exist_ok=True)
        page = str(row['physical_page'])
        subprocess.run([tool, '-f', page, '-l', page, '-singlefile', '-scale-to', '1600', '-png', row['pdf_path'], str(output.with_suffix(''))],
                       check=True, capture_output=True, timeout=60)
        write_json(metadata, {'source_id': row['id'], 'pdf_sha256': row['pdf_sha256'], 'physical_page': row['physical_page'],
                              'image_sha256': sha256(output), 'renderer_sha256': sha256(Path(tool)), 'scale_to': 1600,
                              'visually_reviewed': False, 'rendered_at': now()})
        count += 1
        if count >= limit:
            break
    return {'id': folder.name, 'new_previews': count, 'previews_rendered': len(list((folder / 'previews').glob('*.png'))),
            'planned_previews': len(inputs), 'visual_quality_reviewed': False, 'model_requests': 0}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'render'))
    parser.add_argument('--limit', type=int, default=6)
    args = parser.parse_args()
    result = {'id': prepare()[0].name, 'model_requests': 0} if args.command == 'prepare' else render(limit=args.limit)
    print(json.dumps(result, ensure_ascii=False))
