"""Test document redundancy suppression before opening the new course cohort."""

import argparse
import json
from collections import Counter

import numpy as np

from backend.course_text_index import CourseTextIndex, index_folder, read_json
from backend.text_baseline import rrf
from research.course_facet_retrieval import BASELINES, facets, pair_intervals
from research.course_round_study import Sparse
from research.expand_course_benchmark import load, page_key, shingles, similar
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


CANDIDATES = ('dense_dedup', 'dense_diversity', 'dense_weighted_dedup')
CAPS = {'requests': 20, 'input_tokens': 163_840, 'output_tokens': 0}


class Ranking:
    def __init__(self, index):
        self.index = index
        self.sparse = Sparse(index.sources)
        self.by_id = {row['chunk_id']: i for i, row in enumerate(index.sources)}
        self.fingerprints = [shingles(r['text']) for r in index.sources]
        self.unit_vectors = index.vectors / np.maximum(np.linalg.norm(index.vectors, axis=1, keepdims=True), 1e-12)

    def greedy(self, ranking, query_scores=None):
        selected = []
        for _ in range(5):
            feasible = [i for i in ranking if i not in selected and not any(
                similar(self.fingerprints[i], self.fingerprints[j], .68) for j in selected)]
            if not feasible:
                break
            if query_scores is None:
                selected.append(feasible[0])
            else:
                selected.append(max(feasible, key=lambda i: query_scores[i] - .14 * max(
                    (max(0, float(self.unit_vectors[i] @ self.unit_vectors[j])) for j in selected), default=0)))
        return selected + [i for i in ranking if i not in selected]

    def methods(self, question, vector):
        vector = np.asarray(vector, dtype=np.float32)
        scores = self.unit_vectors @ (vector / np.linalg.norm(vector))
        dense = np.argsort(-scores, kind='stable')[:40].tolist()
        lexical = [self.by_id[r['chunk_id']] for r in self.sparse.search(question)]
        hybrid = rrf(lexical, dense)
        dense_ranks = {i: n for n, i in enumerate(dense, 1)}
        lex_ranks = {i: n for n, i in enumerate(lexical, 1)}
        pool = list(dict.fromkeys(dense + lexical))
        weighted = sorted(pool, key=lambda i: -((.85 / (5 + dense_ranks[i]) if i in dense_ranks else 0)
                    + (.15 / (5 + lex_ranks[i]) if i in lex_ranks else 0)))
        return {'bm25': lexical, 'bge': dense, 'rrf': hybrid,
                'dense_dedup': self.greedy(dense),
                'dense_diversity': self.greedy(dense, scores),
                'dense_weighted_dedup': self.greedy(weighted)}


def evaluate(ranking, questions, vectors, methods):
    outcomes = []
    for row, vector in zip(questions, vectors, strict=True):
        rankings = ranking.methods(row['question'], vector)
        required = {page_key(s) for s in row['sources'].values()}
        for method in methods:
            top = [page_key(ranking.index.sources[i]) for i in rankings[method][:5]]
            outcomes.append({'id': row['id'], 'method': method, 'type': row['type'], 'top5': top,
                             'all_at5': required <= set(top), 'recall_at5': len(required & set(top)) / len(required)})
    summary = {}
    for method in methods:
        values = [r for r in outcomes if r['method'] == method]
        summary[method] = {'hits': sum(r['all_at5'] for r in values), 'n': len(values),
                           'mean_reference_recall': float(np.mean([r['recall_at5'] for r in values])),
                           'by_type': {kind: dict(Counter('hit' if r['all_at5'] else 'miss'
                                       for r in values if r['type'] == kind)) for kind in sorted({r['type'] for r in values})}}
    return outcomes, summary


def run(phase):
    root, spec, _ = load()
    index = CourseTextIndex(index_folder(ROOT, spec['index']))
    ranking = Ranking(index)
    dev = root / 'retrieval_study' / read_json(root / 'retrieval-development.json')['study']
    choice_file = root / 'diversity-selection.json'
    if phase == 'development':
        cases_path = dev / 'questions.json'
        cases = read_json(cases_path)
        keys = list(dict.fromkeys(q for row in cases for q in (row['question'], *facets(row['question']))))
        existing = dict(zip(keys, read_json(dev / 'vectors.json'), strict=True))
        methods = BASELINES + CANDIDATES
        chosen = None
    else:
        choice = read_json(choice_file)
        extension = root / 'extension' / read_json(root / 'extension-pointer.json')['id']
        cases_path = extension / 'holdout-questions.json'
        cases = read_json(cases_path)
        methods = BASELINES + ((choice['chosen'],) if choice['chosen'] else ())
        chosen = choice['chosen']
    protocol = {'phase': phase, 'methods': methods, 'question_hash': sha256(cases_path), 'index': index.id,
                'ready_sha256': spec['ready_sha256'], 'caps': CAPS, 'code_sha256': sha256(ROOT / 'research/course_diversity_followup.py'),
                'chosen': chosen, 'selection_sha256': sha256(choice_file) if phase != 'development' else None,
                'dev_vectors_sha256': sha256(dev / 'vectors.json'), 'paid_api_requests': 0,
                'gate': 'Dev best must beat all baselines. Confirmation all-reference gain >=5 percentage points vs each baseline, '
                        'single-family paired intervals lower bound >0. Multi-family results separately descriptive.'}
    out = root / 'diversity_study' / content_hash(protocol)[:24]
    if not (out / 'protocol.json').exists():
        write_json(out / 'protocol.json', {'spec': protocol, 'at': now()})
    if phase == 'development':
        vectors = [existing[q['question']] for q in cases]
        usage = {'requests': 0}
    else:
        client = LocalModelSession(out / 'inference', caps=CAPS)
        vector_file = out / 'vectors.json'
        if not vector_file.exists():
            write_json(vector_file, client.embed_sync([q['question'] for q in cases]).tolist())
        vectors = read_json(vector_file)
        usage = client.stats()
    outcomes, summary = evaluate(ranking, cases, vectors, methods)
    intervals = pair_intervals(cases, outcomes, methods)
    gate = False
    if phase == 'development':
        best = max(CANDIDATES, key=lambda m: summary[m]['hits'])
        chosen = best if summary[best]['hits'] > max(summary[m]['hits'] for m in BASELINES) else None
    elif chosen:
        gate = all((summary[chosen]['hits'] - summary[m]['hits']) / len(cases) >= .05
                   and intervals[f'{chosen}_vs_{m}']['interval_95'][0] > 0 for m in BASELINES)
    write_json(out / 'predictions.json', outcomes)
    result = {'id': out.name, 'phase': phase, 'summary': summary, 'intervals': intervals,
              'chosen': chosen, 'passes_gate': gate, 'usage': usage, 'at': now()}
    write_json(out / 'results.json', result)
    if phase == 'development':
        write_json(choice_file, {'chosen': chosen, 'id': out.name, 'result_sha256': sha256(out / 'results.json')})
    else:
        write_json(root / 'diversity-confirmation-pointer.json', {'id': out.name})
    print(json.dumps({k: v for k, v in result.items() if k != 'intervals'}, ensure_ascii=False))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('development', 'confirmation'))
    run(parser.parse_args().phase)
