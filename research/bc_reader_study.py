"""Current production versus a two-part reader, on exposed cross-course questions."""

import argparse
import asyncio
import json
import sqlite3
from collections import Counter
from contextlib import closing

from backend.course_answer import CourseAnswerService
from backend.course_text_index import CourseTextIndex, index_folder
from backend.facet_reader import read as facet_read
from backend.text_baseline import pack_chunks
from research.bc_course_audit import SOURCE
from research.bc_packing_ablation import REPORT, read
from research.course_decomposition_answers import inspect, response
from research.course_decomposition_followup import rank_quota
from research.expand_course_benchmark import page_key
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock
from research.verify_course_rounds import audit_ledger

PARENT = SOURCE.parent.parent
METHODS = ('bge', 'production', 'facet_current', 'facet_split')
CAPS = {'requests': 140, 'input_tokens': 1_146_880, 'output_tokens': 143_360}


class ReadOnlyStore:
    def document(self, ident):
        with closing(sqlite3.connect((ROOT / 'data/catalog.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
            db.row_factory = sqlite3.Row
            return dict(db.execute('SELECT * FROM documents WHERE id=?', (ident,)).fetchone())


class FrozenText:
    def __init__(self, index, vectors):
        self._index, self.vectors = index, vectors
        self.lock, self.store = asyncio.Lock(), ReadOnlyStore()

    def index(self):
        return self._index

    def allowed(self, index):
        return {r['document_id'] for r in index.sources}

    async def search(self, question, limit=5):
        return self._index.scope, self._index.search(self.vectors[question], limit=limit)


def prepare():
    cases = [r for r in read(SOURCE / 'expanded-course-silver.json') if r['type'] == 'cross_chapter']
    vectors, queries, files = {}, {}, [SOURCE / 'expanded-course-silver.json']
    for pointer in ('decomposition-selection.json', 'decomposition-confirmation-pointer.json'):
        target = PARENT / 'decomposition_study' / read(PARENT / pointer)['id']
        question_file = ROOT / read(target / 'protocol.json')['spec']['source']
        items = [r for r in read(question_file) if r['type'] == 'cross_chapter']
        unique = []
        for case in items:
            query_file = target / 'query-parts' / (case['id'] + '.json')
            queries[case['id']] = read(query_file)['parts']
            unique.extend([case['question'], *queries[case['id']]])
            files.append(query_file)
        unique = list(dict.fromkeys(unique))
        vectors.update(dict(zip(unique, read(target / 'vectors.json'), strict=True)))
        files += [target / 'protocol.json', target / 'vectors.json', question_file]
    spec = {'cases': [r['id'] for r in cases], 'methods': METHODS, 'caps': CAPS,
            'max_pages': 4, 'context_tokens': 2800, 'output_tokens': 1024,
            'interpretation': 'Exposed 27-course-question exploratory follow-up; no independent confirmation claim.',
            'source_files': {p.relative_to(ROOT).as_posix(): sha256(p) for p in files},
            'code': {name: sha256(ROOT / name) for name in ('research/bc_reader_study.py', 'backend/facet_reader.py',
                                                          'backend/course_answer.py', 'backend/source_focus.py')},
            'primary': 'All reference sources cited; same-model point/unsupported judgments are separate proxies.',
            'promotion': 'Candidate remains experimental until source-independent joint-quality validation.',
            'retrieval': 'Reuse archived question-only decomposition and BGE vectors. Actual production reader code.',
            'paid_api_requests': 0, 'human_gold': False}
    folder = REPORT / 'reader' / content_hash(spec)[:24]
    if not (folder / 'protocol.json').exists():
        write_json(folder / 'protocol.json', {'spec': spec, 'frozen_at': now()})
    write_json(REPORT / 'reader-pointer.json', {'folder': folder.relative_to(ROOT).as_posix()})
    return folder, spec, cases, vectors, queries


async def run():
    folder, spec, cases, vectors, queries = prepare()
    with run_lock(folder):
        index = CourseTextIndex(index_folder(ROOT, '12a9c919b0d0004934f0fc30'))
        text = FrozenText(index, vectors)
        production = CourseAnswerService(ROOT, text, caps=CAPS)
        client = LocalModelSession(folder / 'inference', caps=CAPS)
        source = {r['chunk_id']: r for r in index.sources}
        for case in cases:
            # Production is evaluated through its real method, with read-only sources and frozen vectors.
            path = folder / 'answers' / (case['id'] + '-production.json')
            if not path.exists():
                try:
                    answer = await production.query(case['question'], workspace=folder / 'production')
                except Exception as error:
                    answer = {'error': str(error), 'evidence': [], 'citations': [], 'answer': ''}
                write_json(path, answer)
            prod = read(path)
            original = index.search(vectors[case['question']], limit=10)
            a, b = [index.search(vectors[q], limit=5) for q in queries[case['id']]]
            order = rank_quota([r['chunk_id'] for r in original], [r['chunk_id'] for r in a], [r['chunk_id'] for r in b])
            contexts = {'bge': pack_chunks(original, 2800, limit=4)[0],
                        'facet_current': prod['evidence'],
                        'facet_split': pack_chunks([source[key] for key in order], 2800, limit=4)[0]}
            for method in sorted(contexts, key=lambda m: content_hash([case['id'], m])):
                path = folder / 'answers' / (case['id'] + '-' + method + '.json')
                if path.exists():
                    continue
                evidence = contexts[method]
                try:
                    answer = (response(client, case['question'], evidence, 1024) if method == 'bge'
                              else facet_read(client, case['question'], evidence, max_tokens=1024))
                    if method == 'bge':
                        answer['citations'] = [r for r in evidence if page_key(r) in {tuple(p) for p in answer['citations']}]
                except Exception as error:
                    answer = {'error': type(error).__name__ + ': ' + str(error), 'answer': '', 'citations': []}
                write_json(path, {**answer, 'evidence': evidence})
            grade = folder / 'grades' / (case['id'] + '.json')
            if not grade.exists():
                answers = {m: read(folder / 'answers' / (case['id'] + '-' + m + '.json')) for m in METHODS}
                try:
                    judgment = inspect(client, case, answers)
                except Exception as error:
                    judgment = {'error': str(error)}
                write_json(grade, judgment)
            print(case['id'], flush=True)
            summarize(folder, spec, cases)
        result = summarize(folder, spec, cases)
        for name, digest in spec['source_files'].items():
            assert sha256(ROOT / name) == digest, name
        result['ledgers'] = {name: audit_ledger(folder / path / 'ledger.sqlite') for name, path in
                             [('experimental', 'inference'), ('production', 'production/inference')]}
        write_json(folder / 'verification.json', result)
        return result


def summarize(folder, spec, cases):
    rows = []
    for case in cases:
        required = {page_key(s) for s in case['sources'].values()}
        grade_path = folder / 'grades' / (case['id'] + '.json')
        grades = read(grade_path).get('judgments', {}) if grade_path.exists() else {}
        for method in METHODS:
            path = folder / 'answers' / (case['id'] + '-' + method + '.json')
            if not path.exists():
                continue
            answer = read(path)
            grade = grades.get(method)
            rows.append({'id': case['id'], 'method': method, 'error': answer.get('error'),
                         'all_packed': required <= {page_key(r) for r in answer['evidence']},
                         'all_cited': required <= {page_key(r) for r in answer.get('citations', [])},
                         'all_points_by_judge': bool(grade and len(set(grade['supported_points'])) == len(case['points'])),
                         'unsupported_by_judge': grade.get('unsupported') if grade else None,
                         'grade_missing': grade is None})
    measures = ('all_packed', 'all_cited', 'all_points_by_judge', 'unsupported_by_judge', 'grade_missing', 'error')
    result = {'questions': len(cases), 'completed': dict(Counter(r['method'] for r in rows)),
              'summary': {m: {key: sum(bool(r[key]) for r in rows if r['method'] == m) for key in measures} for m in METHODS},
              'interpretation': spec['interpretation'], 'promoted': False, 'at': now()}
    write_json(folder / 'outcomes.json', rows)
    write_json(folder / 'results.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run', 'summarize'))
    args = parser.parse_args()
    if args.phase == 'run':
        print(json.dumps(asyncio.run(run()), ensure_ascii=False))
    else:
        folder, spec, cases, _, _ = prepare()
        print(folder if args.phase == 'prepare' else json.dumps(summarize(folder, spec, cases), ensure_ascii=False))
