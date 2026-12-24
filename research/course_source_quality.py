"""Apply recorded visual layout masks and detect repeated course-slide content.

The raw PDFs, OCR and initial material inventory remain unchanged. These masks
define the textual research corpus before any question/model outcome is read.
"""

import json
import re
import sqlite3
import unicodedata
from collections import Counter
from contextlib import closing
from pathlib import Path

from research.course_sources import read, text_sha
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def canonical(text):
    lines = [line for line in text.splitlines() if not re.fullmatch(r'\s*Page\s*\d+\s*', line, re.I)]
    return ''.join(c.lower() for c in unicodedata.normalize('NFKC', ''.join(lines)) if c.isalnum())


def repeated(left, right):
    a, b = canonical(left), canonical(right)
    if not a or not b:
        return False
    if a == b or min(len(a), len(b)) >= 80 and (a in b or b in a):
        return True
    if min(len(a), len(b)) < 80:
        return False
    x = {a[i:i + 3] for i in range(len(a) - 2)}
    y = {b[i:i + 3] for i in range(len(b) - 2)}
    return len(x & y) / len(x | y) >= .92


def masked_source(source, review):
    if review['source_id'] != source['id'] or review['physical_page'] != source['physical_page']:
        raise ValueError('Visual source identity or physical page differs')
    kind = review['layout_kind']
    if kind not in ('prose', 'decorative_prose', 'mixed_needs_line_mask', 'biographical_sidebar', 'outline'):
        return None
    lines = list(source['sentences'])
    ranges = review.get('allowed_original_line_ranges')
    if kind == 'mixed_needs_line_mask' and ranges is None:
        raise ValueError('A mixed visual source still lacks explicitly inspected OCR line ranges')
    ranges = ranges if ranges is not None else [[0, len(lines) - 1]]
    included = []
    for start, end in ranges:
        if type(start) is not int or type(end) is not int or not 0 <= start <= end < len(lines):
            raise ValueError('Inspected text mask is outside the original OCR page')
        included.extend(range(start, end + 1))
    if len(set(included)) != len(included):
        raise ValueError('Inspected text masks overlap')
    corrected = {}
    for correction in review.get('transcription_corrections', []):
        index = correction['original_line']
        if index not in included or lines[index] != correction['raw_ocr'] or not correction['verified_against_original_image']:
            raise ValueError('A transcription correction lacks its exact original OCR and inspected page')
        corrected[index] = correction['transcription']
    indices = [i for i in sorted(included) if lines[i].strip() and not re.fullmatch(r'\s*Page\s*\d+\s*', lines[i], re.I)]
    if not indices:
        return None
    projected = [corrected.get(i, lines[i]) for i in indices]
    return {**source, 'original_ocr_text': source['text'], 'original_ocr_sentences': lines,
            'text': '\n'.join(projected), 'sentences': projected, 'original_ocr_line_numbers': indices,
            'indexed_text_sha256': text_sha('\n'.join(projected)), 'visual_layout_kind': kind,
            'visual_mask_sha256': content_hash(review), 'transcription_corrections': review.get('transcription_corrections', []),
            'question_drafting_eligible': review.get('use_in_drafts', kind not in ('biographical_sidebar', 'outline')),
            'evidence_unit': 'original PDF physical page; displayed OCR lines map to original line numbers; recorded transcriptions retain raw OCR'}


def prepare(root=ROOT):
    root = Path(root)
    pointer = read(root / 'research/completion/course_source_pointer.json')
    folder = root / pointer['folder']
    protocol = read(folder / 'protocol.json')
    sources = read(folder / 'sources.json')
    if content_hash(sources) != protocol['spec']['sources_sha256']:
        raise ValueError('Original course-source bytes changed')
    path = folder / 'visual_layout_review.json'
    review = read(path)
    if (review.get('source_plan_id') != pointer['id'] or review.get('source_manifest_sha256') != sha256(folder / 'protocol.json')
            or review.get('status') != 'complete_layout_screen'):
        raise ValueError('Finish and freeze original-page layout inspection before course labeling')
    reviews = {row['source_id']: row for row in review['rows']}
    if len(reviews) != len(sources) or set(reviews) != {r['id'] for r in sources}:
        raise ValueError('The layout screen does not cover exactly the planned original pages')
    prior_pages = protocol['spec']['excluded_prior_evidence_pages']
    with closing(sqlite3.connect((root / 'data/catalog.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        prior = []
        for doc, page in prior_pages:
            row = db.execute('SELECT text FROM pages WHERE document_id=? AND page=?', (doc, page)).fetchone()
            if row:
                prior.append({'document_id': doc, 'physical_page': page, 'text': row[0]})
    corpus, exclusions, aliases = [], [], {}
    for source in sorted(sources, key=lambda r: content_hash(['course-layout-canonical-source', r['id']])):
        layout = reviews[source['id']]
        if sha256(folder / 'previews' / (source['id'] + '.png')) != layout['image_sha256']:
            raise ValueError('An inspected original-page image changed')
        value = masked_source(source, layout)
        if value is None:
            exclusions.append({'source_id': source['id'], 'reason': layout['layout_kind']})
            continue
        old = next((row for row in prior if repeated(source['text'], row['text'])), None)
        if old:
            exclusions.append({'source_id': source['id'], 'reason': 'repeated_historical_slide_content',
                               'prior_document_id': old['document_id'], 'prior_physical_page': old['physical_page']})
            continue
        alias = next((row for row in corpus if repeated(value['text'], row['text'])), None)
        if alias:
            aliases[source['id']] = alias['id']
            exclusions.append({'source_id': source['id'], 'reason': 'repeated_current_textual_source', 'canonical_source_id': alias['id']})
            continue
        corpus.append(value)
    drafting = [row for row in corpus if row['question_drafting_eligible']]
    report = {'source_plan_id': pointer['id'], 'layout_review_sha256': sha256(path), 'source_code_sha256': sha256(Path(__file__)),
              'candidate_original_pages': len(sources), 'original_page_layouts_inspected': len(reviews),
              'textual_corpus_pages': len(corpus), 'question_drafting_pages': len(drafting),
              'textual_course_documents': len({r['document_id'] for r in corpus}),
              'question_drafting_documents': len({r['document_id'] for r in drafting}),
              'exclusions': exclusions, 'exclusion_reasons': dict(Counter(row['reason'] for row in exclusions)), 'aliases': aliases,
              'corpus_sha256': content_hash(corpus), 'drafting_sources_sha256': content_hash(drafting),
              'transcribed_ocr_lines': sum(len(r['transcription_corrections']) for r in corpus),
              'semantic_correctness_of_all_course_claims_verified': False, 'human_gold': False,
              'new_model_requests': 0, 'paid_api_requests': 0, 'checked_at': now()}
    write_json(folder / 'textual_corpus_sources.json', corpus)
    write_json(folder / 'question_drafting_sources.json', drafting)
    write_json(folder / 'source_quality.json', report)
    write_json(root / 'research/completion/course_quality_status.json', report)
    return folder, corpus, drafting, report


if __name__ == '__main__':
    result = prepare()[3]
    print(json.dumps({key: result[key] for key in ('candidate_original_pages', 'textual_corpus_pages',
          'question_drafting_pages', 'question_drafting_documents', 'exclusion_reasons', 'new_model_requests')}, ensure_ascii=False))
