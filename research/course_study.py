"""Course Silver transfer through the same nine-method shared-corpus engine."""

import argparse
import asyncio
import json
from pathlib import Path

from research.confirmation_acquisition import candidate
from research.confirmation_study import CODE as ENGINE_CODE, run_prepared
from research.course_source_quality import prepare as prepare_quality
from research.course_sources import read
from research.local_graph_runtime import OPTIONS
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.validation_normalization import canonical_text

CODE = tuple(dict.fromkeys(('research/course_study.py', 'research/course_grade.py', 'research/course_analysis.py',
                           'research/course_silver.py', 'research/course_sources.py', 'research/course_source_quality.py', *ENGINE_CODE)))


def prepared_inputs(corpus):
    from lightrag.utils_pipeline import make_custom_chunk_id
    documents, sources = [], {}
    for index, source in enumerate(corpus):
        text = canonical_text(source['title'] + '\n' + source['text'])
        doc = {'document_id': source['id'], 'origin_id': source['document_id'], 'title': source['title'],
               'text': text, 'text_sha256': content_hash(text)}
        documents.append(doc)
        sources[make_custom_chunk_id(doc['document_id'], text)] = {**doc, 'sentences': source['sentences'],
            'source_index': index, 'course_source_id': source['id'], 'physical_page': source['physical_page'],
            'original_ocr_line_numbers': source['original_ocr_line_numbers'], 'original_ocr_sha256': source['ocr_sha256'],
            'pdf_sha256': source['pdf_sha256'], 'pdf_url': source['pdf_url'], 'image_url': source['image_url']}
    return documents, sources


def prepare(root=ROOT):
    root = Path(root)
    selected, selected_sha = candidate(root)
    pointer = root / 'research/completion/course_review_pointer.json'
    if not pointer.exists():
        raise ValueError('Generate and freeze the new50-question Silver and separate20 source-scope refusals first')
    cohort = root / read(pointer)['folder']
    labels, protocol = read(cohort / 'dataset.json'), read(cohort / 'protocol.json')
    if (protocol['spec']['candidate_id'] != selected['id'] or labels['answerable_silver'] != 50
            or labels['separate_scope_refusals'] != 20 or labels['ordinary_accuracy_denominator'] != 50 or labels['human_gold']):
        raise ValueError('Course cohort scope, selected candidate or Silver label origin differs')
    if any(sha256(root / name) != digest for name, digest in protocol['spec']['code_sha256'].items()):
        raise ValueError('Course label-generation implementation changed after its freeze')
    if any(sha256(cohort / name) != digest for name, digest in {**labels['files'], **labels['raw_generation_and_review_sha256']}.items()):
        raise ValueError('Course labels or their original generation/review evidence changed')
    _, corpus, _, quality = prepare_quality(root)
    if quality['corpus_sha256'] != protocol['spec']['textual_corpus_sha256']:
        raise ValueError('The textual course corpus changed after labeling')
    documents, sources = prepared_inputs(corpus)
    questions = read(cohort / 'questions.json')
    if (len(questions) != 70 or len({q['id'] for q in questions}) != 70
            or sum(q['type'] == 'scope_refusal' for q in questions) != 20):
        raise ValueError('The fixed course question grid differs')
    n, d = len(questions), len(documents)
    requests = d * 30 + n * 24 + 100
    spec = {'scope': 'Chinese course transfer;50 autonomous OCR Silver and20 separate exact-page scope refusals; no human Gold',
            'source': 'course_silver', 'candidate_id': selected['id'], 'candidate_protocol_sha256': selected_sha,
            'cohort_folder': cohort.relative_to(root).as_posix(), 'cohort_manifest_sha256': sha256(cohort / 'dataset.json'),
            'model': selected['spec']['model'], 'embedding': selected['spec']['embedding'], 'methods': selected['spec']['core_methods'],
            'reader': selected['spec']['reader'], 'graph_options': OPTIONS,
            'official_retrieval': {'mode': 'hybrid', 'top_k': 10, 'chunk_top_k': 8,
                                  'max_entity_tokens': 800, 'max_relation_tokens': 800, 'max_total_tokens': 4000},
            'questions': n, 'ordinary_answerable_questions': 50, 'separate_scope_refusals': 20,
            'documents_sha256': content_hash(documents), 'sources_sha256': content_hash(sources),
            'question_sha256': content_hash(questions), 'textual_course_pages': d,
            'source_quality_layout_sha256': quality['layout_review_sha256'],
            'caps': {'requests': requests, 'input_tokens': requests * 8192, 'output_tokens': d * 12288 + n * (9 * 256 + 2048)},
            'grade_caps': {'requests': n * 9 * 2, 'input_tokens': n * 9 * 2 * 8192, 'output_tokens': n * 9 * 2 * 768},
            'grading_scope': 'two fresh anonymous same-model prompts; conservative point intersection, not expert semantic accuracy',
            'secondary_subset_ids': [], 'secondary_caps': {'requests': 0, 'input_tokens': 0, 'output_tokens': 0},
            'method_order_seed': 'independent-confirmation-method-order-v1',
            'code_sha256': {name: sha256(root / name) for name in CODE},
            'no_cloud_or_historical_course_vectors_reused': True, 'inference_reads_references': False,
            'human_gold': False, 'paid_api_request_cap': 0}
    ident = content_hash(spec)[:24]
    target = root / 'research/completion/confirmation_course_silver_study_pointer.json'
    if target.exists() and read(target)['id'] != ident:
        raise ValueError('The course transfer experiment cannot silently reset its data or configuration')
    folder = root / 'data/reproduction_local/confirmation_studies' / ident
    if (folder / 'protocol.json').exists():
        if read(folder / 'protocol.json')['spec'] != spec:
            raise ValueError('Frozen course transfer execution changed')
        for name, value in [('questions.json', questions), ('documents.json', documents), ('sources.json', sources)]:
            if read(folder / name) != value:
                raise ValueError('Frozen course transfer inputs changed')
    else:
        write_json(folder / 'protocol.json', {'id': ident, 'spec': spec, 'frozen_at': now()})
        for name, value in [('questions.json', questions), ('documents.json', documents), ('sources.json', sources)]:
            write_json(folder / name, value)
        for name in CODE:
            copy = folder / 'source_original' / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes((root / name).read_bytes())
    write_json(target, {'id': ident, 'folder': folder.relative_to(root).as_posix()})
    return folder, spec, documents, sources


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'dense', 'graph', 'primary'))
    parser.add_argument('--limit', type=int, default=8)
    args = parser.parse_args()
    folder, spec, documents, sources = prepare()
    result = {'id': folder.name, 'course_pages': len(documents), 'model_requests': 0} if args.phase == 'prepare' else asyncio.run(
        run_prepared(folder, spec, documents, sources, args.phase, limit=args.limit))
    print(json.dumps(result, ensure_ascii=False))
