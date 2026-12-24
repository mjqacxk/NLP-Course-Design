"""Offline acceptance for the 120-question release and follow-up receipts."""

import json
from collections import Counter

from backend.course_text_index import CourseTextIndex, index_folder, read_json
from research.course_benchmark_supplement import validate_rows
from research.course_extension import arithmetic
from research.course_facet_retrieval import FIRST_RELEASE
from research.expand_course_benchmark import load, page_key, source_records
from research.course_rounds import frozen
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.verify_course_rounds import audit_ledger


def by_pointer(root, folder, pointer):
    return root / folder / read_json(root / pointer)['id']


def verify():
    root, spec, _ = load()
    target = by_pointer(root, 'extension', 'extension-pointer.json')
    manifest = read_json(target / 'manifest.json')
    pointer = read_json(root / 'extension-pointer.json')
    assert sha256(target / 'manifest.json') == pointer['manifest_sha256']
    for name, digest in manifest['files_sha256'].items():
        assert sha256(target / name) == digest, name
    original = root / 'releases' / FIRST_RELEASE
    for name, digest in read_json(original / 'manifest.json')['files_sha256'].items():
        assert sha256(original / name) == digest, name
    previous = read_json(original / 'expanded-course-silver.json')
    course = read_json(target / 'expanded-course-silver.json')
    new = read_json(target / 'holdout-questions.json')
    assert len(previous) == 67 and len(new) == 53 and course == previous + new
    before_visual = read_json(root / 'extension/7872a517bd83485f83f9e41b/holdout-questions.json')
    assert [r for r in before_visual if r['type'] == 'cross_chapter'] == [r for r in new if r['type'] == 'cross_chapter']
    assert read_json(target / 'questions-only.json') == [{'id': r['id'], 'question': r['question']} for r in new]
    assert len(read_json(target / 'graph40-evaluation.json')) == 17
    assert len(read_json(target / 'refusal-controls.json')) == 24
    index = CourseTextIndex(index_folder(ROOT, spec['index']))
    assert sha256(index_folder(ROOT, index.id) / 'ready.json') == spec['ready_sha256']
    validate_rows(course, {page_key(row): row for row in index.sources})
    rounds, _, groups = frozen()
    _, exposed, _, _, _, old_path = source_records(rounds, groups, index.sources)
    assert sha256(old_path) == spec['old_catalog_sha256']
    old_pages = exposed | {page_key(s) for row in previous for s in row['sources'].values()}
    new_pages = {page_key(s) for row in new for s in row['sources'].values()}
    assert not old_pages & new_pages
    for row in course:
        if row.get('image'):
            assert sha256(target / row['image']) == row['image_sha256']
        if row.get('numeric'):
            arithmetic(row['numeric'])

    graph = by_pointer(root, 'graph_followup', 'graph-followup-pointer.json')
    new_base = by_pointer(root, 'diversity_study', 'diversity-confirmation-pointer.json')
    dev_split = by_pointer(root, 'decomposition_study', 'decomposition-selection.json')
    test_split = by_pointer(root, 'decomposition_study', 'decomposition-confirmation-pointer.json')
    answers = by_pointer(root, 'decomposition_answers', 'decomposition-answers-pointer.json')
    dropout = by_pointer(root, 'bridge_dropout', 'bridge-dropout-pointer.json')
    records = [
        (root / 'retrieval_study/0d1a29afe5e4387e052cd323', 'inference'),
        (graph, f"data/course_design/indexes/{spec['graph_index']}/query_inference"),
        (root / 'diversity_study/b9c293f89d147112f77a0000', 'inference'),
        (new_base, 'inference'), (dev_split, 'inference'), (test_split, 'inference'), (answers, 'inference'),
        (root / 'bridge_dropout/58f1c4fc512da4e5e8315ffc', 'inference'), (dropout, 'inference'),
    ]
    usages = {}
    for study, ledger in records:
        usages[study.name] = audit_ledger(study / ledger / 'ledger.sqlite')['usage']
        assert usages[study.name]['requests'] == usages[study.name].get('success', 0)
    for study in (dev_split, test_split):
        allowed = {row['question'] for row in read_json(study / 'questions-only.json')}
        for path in (study / 'inference/requests').glob('*.json'):
            row = read_json(path)
            if row['kind'] == 'llm':
                assert row['request_json']['messages'][-1]['content'] in allowed
    for study, predictions in ((new_base, 'predictions.json'), (dev_split, 'outcomes.json'), (test_split, 'outcomes.json')):
        observed = read_json(study / predictions)
        for method, row in read_json(study / 'results.json')['summary'].items():
            subset = [r for r in observed if r['method'] == method]
            assert len(subset) == row['n'] and sum(r['all_at5'] for r in subset) == row['hits']
    assert len(read_json(graph / 'outcomes.json')) == 51
    assert len(read_json(answers / 'predictions.json')) == 33
    assert len(read_json(dropout / 'predictions.json')) == 18
    protection = read_json(ROOT / 'research/rectification/baseline.json')['protected_files']
    for name, digest in protection.items():
        assert sha256(ROOT / name) == digest, name
    assert sha256(ROOT / '.env') == read_json(ROOT / 'research/answer_quality/integrity-before.json')['env_sha256']
    total = Counter()
    for usage in usages.values():
        total.update(usage)
    report = {'at': now(), 'release': target.name, 'files_verified': len(manifest['files_sha256']), 'questions': len(course),
              'new_questions': len(new), 'new_physical_pages': len(new_pages),
              'new_adjacent_items': manifest['holdout_adjacency']['new_page_adjacent_to_prior_evidence'],
              'source_pdfs': len(manifest['pdf_hashes_verified']), 'protected_files': len(protection),
              'image_previews': sum(bool(row.get('image')) for row in course),
              'usage': dict(total), 'paid_api_requests': 0, 'ledgers': usages,
              'graph_comparison': graph.name, 'retrieval_baselines': new_base.name,
              'decomposition_confirmation': test_split.name, 'answer_comparison': answers.name, 'bridge_dropout': dropout.name}
    write_json(root / 'extension-verification.json', report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    verify()
