"""Frozen local retrieval experiment for conjunctive course questions."""

import argparse
import json
import re
from collections import Counter, defaultdict

import numpy as np

from backend.course_text_index import CourseTextIndex, index_folder, read_json
from backend.text_baseline import rrf
from research.course_round_study import Sparse
from research.expand_course_benchmark import load, page_key
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


FIRST_RELEASE = '4fc29f52303d049810de871b'
BASELINES = ('bm25', 'bge', 'rrf')
CANDIDATES = ('facet_quota', 'facet_rrf', 'rank_agreement')
CAPS = {'requests': 160, 'input_tokens': 1_310_720, 'output_tokens': 0}
PATTERN = re.compile(r'[？?；;]|[，。](?=(?:那|其|前者|后者|还|再|接着|另|第二|两者|下一|在此基础上|若|应|请|又|如果|最后))')


def facets(question):
    parts = [p.strip(' ，。？?') for p in PATTERN.split(question) if len(p.strip(' ，。？?')) >= 6]
    return parts[:3] if len(parts) >= 2 else [question]


def ids(rows):
    return [row['chunk_id'] for row in rows]


def retrieval(index, sparse, question, embeddings):
    dense = ids(index.search(embeddings[question], limit=40))
    lexical = ids(sparse.search(question))
    fusion = rrf(lexical, dense)
    alternatives = []
    for part in facets(question):
        alternatives.append(rrf(ids(sparse.search(part)), ids(index.search(embeddings[part], limit=40))))
    quota = list(dict.fromkeys([*fusion[:2], *(rank[0] for rank in alternatives if rank), *fusion]))
    weights = defaultdict(float)
    for weight, ranking in [(1, fusion), *[(.75 / len(alternatives), ranking) for ranking in alternatives]]:
        for rank, identifier in enumerate(ranking, 1):
            weights[identifier] += weight / (10 + rank)
    reranked = sorted(weights, key=lambda key: (-weights[key], key))
    agreement = defaultdict(float)
    for weight, ranking in ((.35, lexical), (.65, dense)):
        for rank, key in enumerate(ranking, 1):
            agreement[key] += weight / (5 + rank)
    return {'bm25': lexical, 'bge': dense, 'rrf': fusion,
            'facet_quota': quota, 'facet_rrf': reranked,
            'rank_agreement': sorted(agreement, key=lambda key: (-agreement[key], key))}


def prepare(label, path=None):
    root, old, _ = load()
    if path is None:
        path = root / 'releases' / FIRST_RELEASE / 'expanded-course-silver.json'
    if label == 'development':
        chosen = None
    else:
        choice = read_json(root / 'retrieval-development.json')
        chosen = choice['chosen']
        if not chosen:
            raise ValueError('No candidate met the development selection condition')
    rows = [r for r in read_json(path) if r['scope'] == 'new_course']
    if not rows:
        raise ValueError('No OCR evaluation questions')
    spec = {'label': label, 'source': str(path.relative_to(ROOT)), 'source_sha256': sha256(path),
            'index': old['index'], 'index_ready_sha256': old['ready_sha256'],
            'model': 'bge-m3-fp16-local', 'caps': CAPS,
            'methods': list(BASELINES + CANDIDATES if chosen is None else BASELINES + (chosen,)),
            'selection': 'Largest all-reference Recall@5 on development; positive vs max baseline; tie by fixed method order.',
            'main_metric': 'At rank 5, all frozen physical reference pages present; page identity only.',
            'threshold': .05, 'test_rule': 'Compare with both BM25 and BGE and RRF; full and per-source diagnostics. No promotion from point estimates alone.',
            'code_sha256': sha256(ROOT / 'research/course_facet_retrieval.py'),
            'questions_sha256': content_hash(rows), 'paid_api_requests': 0}
    target = root / 'retrieval_study' / content_hash(spec)[:24]
    if not (target / 'protocol.json').exists():
        write_json(target / 'protocol.json', {'spec': spec, 'created_at': now()})
        write_json(target / 'questions.json', rows)
    return target


def pair_intervals(rows, outcomes, methods):
    # Retain multi-source questions in the descriptive total. For intervals,
    # use the subset that can be assigned to a single source family.
    lookup = {(o['id'], o['method']): o['all_at5'] for o in outcomes}
    pairs = {}
    for control in BASELINES:
        for candidate in (m for m in methods if m not in BASELINES):
            by_family = defaultdict(list)
            for row in rows:
                families = row['source_families']
                if len(families) == 1:
                    diff = int(lookup[row['id'], candidate]) - int(lookup[row['id'], control])
                    by_family[families[0]].append(diff)
            rng = np.random.default_rng(20261108)
            clusters = list(by_family.values())
            if not clusters:
                continue
            samples = [np.mean([v for i in rng.integers(0, len(clusters), len(clusters)) for v in clusters[i]])
                       for _ in range(2500)]
            pairs[f'{candidate}_vs_{control}'] = {'single_family_n': sum(map(len, clusters)),
                'family_clusters': len(clusters), 'interval_95': np.quantile(samples, [.025, .975]).tolist(),
                'by_family': {key: {'n': len(values), 'net_gain': sum(values)} for key, values in by_family.items()}}
    return pairs


def run(target):
    spec = read_json(target / 'protocol.json')['spec']
    rows = read_json(target / 'questions.json')
    if (content_hash(spec)[:24] != target.name or content_hash(rows) != spec['questions_sha256']
            or sha256(ROOT / spec['source']) != spec['source_sha256']
            or sha256(ROOT / 'research/course_facet_retrieval.py') != spec['code_sha256']):
        raise ValueError('Frozen retrieval input changed')
    directory = index_folder(ROOT, spec['index'])
    if sha256(directory / 'ready.json') != spec['index_ready_sha256']:
        raise ValueError('Frozen index changed')
    index = CourseTextIndex(directory)
    sparse = Sparse(index.sources)
    by_id = {s['chunk_id']: page_key(s) for s in index.sources}
    queries = list(dict.fromkeys(q for row in rows for q in (row['question'], *facets(row['question']))))
    client = LocalModelSession(target / 'inference', caps=spec['caps'])
    path = target / 'vectors.json'
    if not path.exists():
        write_json(path, client.embed_sync(queries).tolist())
    embeddings = dict(zip(queries, read_json(path), strict=True))
    outcomes = []
    for row in rows:
        rankings = retrieval(index, sparse, row['question'], embeddings)
        needed = {page_key(s) for s in row['sources'].values()}
        for method in spec['methods']:
            top = rankings[method][:5]
            found = needed & {by_id[k] for k in top}
            outcomes.append({'id': row['id'], 'type': row['type'], 'method': method, 'all_at5': found == needed,
                'recall_at5': len(found) / len(needed), 'reference_count': len(needed), 'top5': [by_id[k] for k in top]})
    summary = {}
    for method in spec['methods']:
        predicted = [r for r in outcomes if r['method'] == method]
        summary[method] = {'n': len(predicted), 'hits': sum(r['all_at5'] for r in predicted),
            'recall_at5': float(np.mean([r['recall_at5'] for r in predicted])),
            'by_type': {kind: dict(Counter('hit' if r['all_at5'] else 'miss' for r in predicted if r['type'] == kind))
                        for kind in sorted({r['type'] for r in predicted})}}
    results = {'id': target.name, 'summary': summary, 'pairs': pair_intervals(rows, outcomes, spec['methods']),
               'usage': client.stats(), 'at': now()}
    write_json(target / 'predictions.json', outcomes)
    write_json(target / 'results.json', results)
    if spec['label'] == 'development':
        top = max(CANDIDATES, key=lambda m: summary[m]['hits'])
        chosen = top if summary[top]['hits'] > max(summary[b]['hits'] for b in BASELINES) else None
        write_json(target.parent.parent / 'retrieval-development.json', {'study': target.name, 'chosen': chosen,
                   'results_sha256': sha256(target / 'results.json'), 'candidates': summary})
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('label', choices=('development', 'confirmation'))
    parser.add_argument('--dataset')
    args = parser.parse_args()
    print(json.dumps(run(prepare(args.label, ROOT / args.dataset if args.dataset else None)), ensure_ascii=False))
