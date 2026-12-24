"""Question-only decomposition on a frozen cross-PDF diagnostic cohort."""

import argparse
import json
from collections import Counter

import numpy as np

from backend.course_text_index import CourseTextIndex, index_folder, read_json
from backend.text_baseline import rrf
from research.course_facet_retrieval import FIRST_RELEASE
from research.course_round_study import Sparse
from research.expand_course_benchmark import load, page_key
from research.local_reproduction_client import STRING, object_schema
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.verify_course_rounds import audit_ledger


PROMPT = (
    '把复合NLP课程问题改写成两条互补的中文搜索查询，每条独立、自足，保留该子问题涉及的技术名词。'
    '若是比较题，每条分别针对一个对象及问题所问维度；若需要多步，分别检索定位线索和最终所问的属性。'
    '不要回答问题、补充可能答案、猜测数字或指定课件页码，不使用外部知识。只输出两条简洁查询。'
)
SCHEMA = object_schema({'first': STRING, 'second': STRING})
BASELINES = ('bm25', 'bge', 'rrf')
ALTERNATIVES = ('split_dense', 'split_hybrid')
CAPS = {'requests': 48, 'input_tokens': 393_216, 'output_tokens': 12_288}


def rank_quota(original, a, b):
    # Interleave at equal rank, retaining the whole-question top hit.
    order = [original[0]] if original else []
    for left, right in zip(a[:5], b[:5], strict=False):
        order.extend((left, right))
    return list(dict.fromkeys([*order, *a, *b, *original]))


def experiment(phase):
    parent, meta, _ = load()
    if phase == 'development':
        source = parent / 'releases' / FIRST_RELEASE / 'expanded-course-silver.json'
        methods = BASELINES + ALTERNATIVES
    else:
        selection = read_json(parent / 'decomposition-selection.json')
        if not selection['chosen']:
            print('Development selection gate not passed; confirmation not run.')
            return None
        source = parent / 'extension' / read_json(parent / 'extension-pointer.json')['id'] / 'holdout-questions.json'
        methods = BASELINES + (selection['chosen'],)
    cases = [row for row in read_json(source) if row['type'] == 'cross_chapter']
    spec = {'phase': phase, 'methods': methods, 'source': str(source.relative_to(ROOT)), 'source_sha256': sha256(source),
            'prompt': PROMPT, 'schema': SCHEMA, 'code_sha256': sha256(ROOT / 'research/course_decomposition_followup.py'),
            'index': meta['index'], 'index_ready_sha256': meta['ready_sha256'], 'qwen': 'qwen3-4b-q4km',
            'embedding': 'bge-m3-fp16-local', 'caps': CAPS, 'paid_api_requests': 0,
            'gate': 'Select on 16 development questions only if at least 2 more all-reference hits than each baseline. '
                    'Confirmation reports fixed-method paired wins/losses on 11 page-disjoint cross-PDF questions. '
                    'A repeat of +2 is descriptive given shared source families. No production promotion.'}
    target = parent / 'decomposition_study' / content_hash(spec)[:24]
    if not (target / 'protocol.json').exists():
        write_json(target / 'protocol.json', {'spec': spec, 'at': now()})
        write_json(target / 'questions-only.json', [{'id': row['id'], 'question': row['question']} for row in cases])
    client = LocalModelSession(target / 'inference', caps=CAPS)
    queries = {}
    for row in cases:
        path = target / 'query-parts' / f"{row['id']}.json"
        if not path.exists():
            try:
                raw = client.chat([{'role': 'system', 'content': PROMPT}, {'role': 'user', 'content': row['question']}],
                                  schema=SCHEMA, max_tokens=220)
                parsed = json.loads(raw)
                parts = [parsed[key].strip() for key in ('first', 'second')]
                if not all(4 <= len(p) <= 160 for p in parts) or parts[0] == parts[1]:
                    raise ValueError('Invalid or repeated subqueries')
                write_json(path, {'parts': parts, 'raw': raw})
            except (RuntimeError, ValueError) as error:
                write_json(path, {'parts': [row['question'], row['question']], 'error': str(error)})
        queries[row['id']] = read_json(path)['parts']
    unique = list(dict.fromkeys(q for row in cases for q in [row['question'], *queries[row['id']]]))
    if not (target / 'vectors.json').exists():
        write_json(target / 'vectors.json', client.embed_sync(unique).tolist())
    vectors = dict(zip(unique, read_json(target / 'vectors.json'), strict=True))
    directory = index_folder(ROOT, meta['index'])
    if sha256(directory / 'ready.json') != meta['ready_sha256']:
        raise ValueError('Frozen index changed')
    index = CourseTextIndex(directory)
    sparse = Sparse(index.sources)
    by_id = {row['chunk_id']: page_key(row) for row in index.sources}
    outcomes = []
    for row in cases:
        q = row['question']
        a, b = queries[row['id']]
        qs = list(dict.fromkeys((q, a, b)))
        dense = {part: [p['chunk_id'] for p in index.search(vectors[part], limit=40)] for part in qs}
        lexical = {part: [p['chunk_id'] for p in sparse.search(part)] for part in qs}
        fusion = {part: rrf(lexical[part], dense[part]) for part in qs}
        rankings = {'bm25': lexical[q], 'bge': dense[q], 'rrf': fusion[q],
                    'split_dense': rank_quota(dense[q], dense[a], dense[b]),
                    'split_hybrid': rank_quota(fusion[q], fusion[a], fusion[b])}
        required = {page_key(p) for p in row['sources'].values()}
        for method in methods:
            top = [by_id[x] for x in rankings[method][:5]]
            outcomes.append({'id': row['id'], 'method': method, 'top5': top, 'all_at5': required <= set(top),
                'partial_recall': len(required & set(top)) / len(required)})
    summary = {m: {'hits': sum(r['method'] == m and r['all_at5'] for r in outcomes), 'n': len(cases),
                  'mean_recall': float(np.mean([r['partial_recall'] for r in outcomes if r['method'] == m]))} for m in methods}
    selected = max(ALTERNATIVES, key=lambda key: summary[key]['hits']) if phase == 'development' else methods[-1]
    passes = all(summary[selected]['hits'] - summary[b]['hits'] >= 2 for b in BASELINES)
    paired = {}
    lookup = {(row['id'], row['method']): row['all_at5'] for row in outcomes}
    for baseline in BASELINES:
        paired[baseline] = dict(Counter('win' if lookup[r['id'], selected] > lookup[r['id'], baseline]
            else 'loss' if lookup[r['id'], selected] < lookup[r['id'], baseline] else 'tie' for r in cases))
    result = {'id': target.name, 'phase': phase, 'summary': summary, 'selected': selected,
              'passes_descriptive_threshold': passes, 'paired': paired,
              'usage': audit_ledger(target / 'inference/ledger.sqlite')['usage'], 'paid_api_requests': 0, 'at': now()}
    write_json(target / 'outcomes.json', outcomes)
    write_json(target / 'results.json', result)
    if phase == 'development':
        write_json(parent / 'decomposition-selection.json', {'id': target.name, 'chosen': selected if passes else None,
                                                            'result_sha256': sha256(target / 'results.json')})
    else:
        write_json(parent / 'decomposition-confirmation-pointer.json', {'id': target.name})
    print(json.dumps(result, ensure_ascii=False))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('development', 'confirmation'))
    experiment(parser.parse_args().phase)
