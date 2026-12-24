"""Frozen full-corpus text controls, answer evidence proxies and local HTTP timings."""
import argparse
import json
import math
import time
from collections import Counter

import httpx
import numpy as np

from backend.course_answer import SYSTEM, parse_answer
from backend.source_focus import normalized_positions
from backend.course_text_index import CourseTextIndex, index_folder, read_json
from backend.text_baseline import pack_chunks, rrf, tokens
from research.course_rounds import frozen
from research.local_reproduction_client import ANSWER_SCHEMA
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json

METHODS = ('bm25', 'bge', 'rrf')
CAPS = {'requests': 320, 'input_tokens': 2_621_440, 'output_tokens': 245_760}


def prepare():
    parent, spec, _ = frozen()
    unit = parent / 'unit_bank' / read_json(parent / 'unit-bank-pointer.json')['id']
    all_rows = read_json(parent / 'bank.json') + read_json(unit / 'bank.json')
    eligible, seen = [], set()
    for row in all_rows:
        key = ''.join(row['question'].casefold().split()).strip('？?。')
        if row['eligible'] and key not in seen:
            seen.add(key)
            eligible.append(row)
    eligible.sort(key=lambda row: content_hash(['course-confirm-v1', row['id']]))
    confirmation = [r for r in eligible if r['split'] == 'confirmation']
    selected = []
    for kind in ('definition', 'principle', 'comparison', 'multi_evidence'):
        selected.extend([r for r in confirmation if r['type'] == kind][:15])
    selected.extend(r for r in confirmation if r not in selected)
    selected = selected[:60]
    if len(selected) < 30:
        raise ValueError('Need at least 30 eligible confirmation questions before the comparison')
    # Keep the quality cohort restricted to eligible labels. Performance-only inputs are not scored for quality.
    performance = selected + [r for r in all_rows if r['split'] == 'confirmation' and r['id'] not in {s['id'] for s in selected}]
    performance = performance[:60]
    plans = {'index': spec['index'], 'questions_sha256': content_hash(selected), 'system': SYSTEM,
             'index_ready_sha256': sha256(index_folder(ROOT, spec['index']) / 'ready.json'),
             'methods': METHODS, 'budget': 2800, 'pages': 4, 'max_output': 1024, 'caps': CAPS,
             'primary': 'Necessary literal keyword AND its reference-page citation; Silver proxy, not semantic correctness',
             'analysis': 'Question-paired results; PDF-cluster bootstrap on single-PDF evidence subset; multi-PDF descriptive',
             'sample_rule': 'All eligible confirmation items up to 60, minimum 30; fixed before method answers. Separate 60-input performance cohort.',
             'performance_sha256': content_hash(performance),
             'bm25': {'k1': 1.2, 'b': .75, 'idf': 'log1p((N-df+0.5)/(df+0.5))'},
             'refusal_questions': [f'请给出{model}在本课程尚未公开的期末隐藏测试集上的精确{metric}。' for model in ('Transformer','BERT','GPT','RNN','CRF','HMM') for metric in ('准确率','F1分数','训练秒数','显存峰值')],
             'code_sha256': {name: sha256(ROOT / name) for name in ('research/course_round_study.py', 'backend/course_answer.py', 'backend/text_baseline.py')}}
    target = parent / 'study' / content_hash(plans)[:24]
    if not (target / 'protocol.json').exists():
        write_json(target / 'protocol.json', {'spec': plans, 'at': now()})
        write_json(target / 'questions.json', selected)
        write_json(target / 'performance-questions.json', performance)
        write_json(target / 'eligible-bank.json', eligible)
    write_json(parent / 'study-pointer.json', {'id': target.name})
    return target


class Sparse:
    def __init__(self, sources):
        self.sources = sources
        self.counts = [Counter(tokens(s['text'])) for s in sources]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / len(self.lengths)
        self.df = Counter(word for c in self.counts for word in c)

    def search(self, question):
        words = set(tokens(question))
        scores = []
        for i, counts in enumerate(self.counts):
            value = 0
            for word in words:
                f = counts[word]
                if f:
                    idf = math.log1p((len(self.counts) - self.df[word] + 0.5) / (self.df[word] + 0.5))
                    value += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * self.lengths[i] / self.average))
            scores.append(value)
        return [self.sources[i] for i in sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:40] if scores[i] > 0]


def score(case, answer, citations):
    actual = {(s['document_id'], s['page_start']) for s in citations}
    refs, points, joint = set(), [], []
    for point in case['points']:
        source = case['sources'][point['source']]
        reference = (source['document_id'], source['page_start'])
        refs.add(reference)
        hit = normalized_positions(point['keyword'])[0] in normalized_positions(answer)[0]
        points.append(hit)
        joint.append(hit and reference in actual)
    return {'point_proxy': sum(points) / len(points), 'joint_proxy': sum(joint) / len(joint),
            'all_reference_pages': refs <= actual, 'reference_count': len(refs),
            'source_pdfs': sorted({key[0] for key in refs})}


def run(target, *, replay=False):
    spec = read_json(target / 'protocol.json')['spec']
    cases = read_json(target / 'questions.json')
    if content_hash(spec)[:24] != target.name or content_hash(cases) != spec['questions_sha256'] or any(sha256(ROOT / name) != value for name, value in spec['code_sha256'].items()):
        raise ValueError('Frozen experiment changed')
    if sha256(index_folder(ROOT, spec['index']) / 'ready.json') != spec['index_ready_sha256']:
        raise ValueError('Frozen index changed')
    index = CourseTextIndex(index_folder(ROOT, spec['index']))
    sparse = Sparse(index.sources)
    client = LocalModelSession(target / 'inference', caps=spec['caps'])
    vectors_path = target / 'query-vectors.json'
    if not vectors_path.exists():
        if replay:
            raise ValueError('Missing frozen query vectors')
        write_json(vectors_path, client.embed_sync([row['question'] for row in cases]))
    vectors = read_json(vectors_path)
    observations = []
    for case, vector in zip(cases, vectors, strict=True):
        ranked = {'bm25': sparse.search(case['question']), 'bge': index.search(vector, limit=40)}
        by_id = {row['chunk_id']: row for row in index.sources}
        ranked['rrf'] = [by_id[key] for key in rrf([r['chunk_id'] for r in ranked['bm25']], [r['chunk_id'] for r in ranked['bge']])]
        for method in METHODS:
            path = target / 'answers' / (case['id'] + '-' + method + '.json')
            if not path.exists():
                if replay:
                    raise ValueError('Missing frozen answer')
                evidence, budget = pack_chunks(ranked[method], 2800, limit=4)
                started = time.perf_counter()
                try:
                    raw = client.chat([{'role': 'system', 'content': spec['system']}, {'role': 'user', 'content': json.dumps({
                        'question': case['question'], 'conversation_context': [],
                        'evidence': [{'id': 'C' + str(i + 1), 'text': row['text']} for i, row in enumerate(evidence)]}, ensure_ascii=False)}],
                        schema=ANSWER_SCHEMA, max_tokens=spec['max_output'])
                    answer, citations = parse_answer(raw, evidence)
                    data = {'answer': answer, 'citations': citations, 'raw': raw, 'evidence': evidence,
                            'context': budget, 'elapsed_s': time.perf_counter() - started}
                except Exception as error:
                    data = {'answer': '', 'citations': [], 'error': type(error).__name__ + ': ' + str(error), 'elapsed_s': time.perf_counter() - started}
                write_json(path, data)
            data = read_json(path)
            recall = {(s['document_id'], s['page_start']) for s in ranked[method][:5]}
            needed = {(case['sources'][p['source']]['document_id'], case['sources'][p['source']]['page_start']) for p in case['points']}
            observations.append({'id': case['id'], 'method': method, 'type': case['type'], **score(case, data['answer'], data['citations']),
                'all_references_at5': needed <= recall, 'recall_at5': len(needed & recall) / len(needed),
                'elapsed_s': data['elapsed_s'], 'error': data.get('error')})
        print('compare', case['id'], flush=True)
    summaries = {method: {'n': len(cases), **{key: float(np.mean([r[key] for r in observations if r['method'] == method]))
                 for key in ('point_proxy', 'joint_proxy', 'all_reference_pages', 'all_references_at5', 'recall_at5')},
                 'failures': sum(bool(r['error']) for r in observations if r['method'] == method)} for method in METHODS}
    intervals = {}
    for baseline in ('bm25', 'bge'):
        clusters = {}
        rows = {(row['id'], row['method']): row for row in observations}
        for case in cases:
            first, second = rows[(case['id'], baseline)], rows[(case['id'], 'rrf')]
            if len(first['source_pdfs']) == 1:
                clusters.setdefault(first['source_pdfs'][0], []).append(second['joint_proxy'] - first['joint_proxy'])
        rng = np.random.default_rng(20261108)
        values = list(clusters.values())
        samples = [float(np.mean([v for i in rng.integers(0, len(values), len(values)) for v in values[i]])) for _ in range(5000)] if values else []
        intervals[baseline] = {'pdf_clusters': len(values), 'n': sum(map(len, values)),
            'mean_difference': float(np.mean([v for group in values for v in group])) if values else None,
            'paired_pdf_cluster_95ci': np.quantile(samples, [.025, .975]).tolist() if samples else None}
    result = {'summaries': summaries, 'comparisons': intervals, 'observations': observations, 'usage': client.stats(), 'at': now()}
    write_json(target / 'results.json', result)
    return result


def http_checks(target):
    cases = read_json(target / 'performance-questions.json')
    spec = read_json(target / 'protocol.json')['spec']
    if content_hash(spec)[:24] != target.name or content_hash(cases) != spec['performance_sha256']:
        raise ValueError('Frozen performance inputs changed')
    observations = []
    with httpx.Client(base_url='http://127.0.0.1:8767', trust_env=False, timeout=300) as http:
        for warm in (False, True):
            for case in cases:
                path = target / 'http' / (case['id'] + ('-warm.json' if warm else '-cold.json'))
                if not path.exists():
                    began = time.perf_counter()
                    events, lines, kind, first_status, first_answer = [], [], None, None, None
                    # A fresh conversation isolates each item; server-side model cache is reused on the warm pass.
                    request_id = content_hash(['course-round-http', target.name, case['id'], warm])[:32]
                    recovered = http.get('/api/chat-runs/' + request_id).status_code == 200
                    began = time.perf_counter()
                    with http.stream('POST', '/api/chat', json={'question': case['question'], 'retrieval': 'course', 'request_id': request_id}) as response:
                        response.raise_for_status()
                        for line in response.iter_lines():
                            lines.append(line)
                            if line.startswith('event: '):
                                kind = line[7:]
                            elif line.startswith('data: '):
                                data = json.loads(line[6:])
                                events.append({'kind': kind, 'data': data})
                                if kind == 'status' and first_status is None:
                                    first_status = time.perf_counter() - began
                                if kind == 'token' and first_answer is None:
                                    first_answer = time.perf_counter() - began
                    write_json(path, {'events': events, 'first_status_s': first_status, 'answer_arrival_s': first_answer,
                        'total_s': time.perf_counter() - began, 'request_id': request_id, 'recovered_request': recovered})
                    path.with_suffix('.sse').write_text('\n'.join(lines), encoding='utf-8')
                data = read_json(path)
                done = next((e['data'] for e in data['events'] if e['kind'] == 'done'), None)
                answer = ''.join(e['data']['text'] for e in data['events'] if e['kind'] == 'token')
                citations = done['citations'] if done else []
                source_times = []
                for source in citations:
                    step = time.perf_counter()
                    image = http.get(f"/api/documents/{source['document_id']}/pages/{source['page_start']}/image")
                    source_times.append({'seconds': time.perf_counter() - step, 'status': image.status_code, 'bytes': len(image.content)})
                observations.append({'id': case['id'], 'warm': warm, **{key: data[key] for key in ('first_status_s', 'answer_arrival_s', 'total_s')},
                    'complete': done is not None, 'cache_hit': done.get('answer_cache_hit') if done else False,
                    'recovered_request': data.get('recovered_request', False),
                    'quality_eligible': case['eligible'], 'score': score(case, answer, citations) if case['eligible'] else None, 'source_images': source_times})
                print('http', case['id'], warm, flush=True)
    timings = {}
    for warm in (False, True):
        rows = [r for r in observations if r['warm'] == warm]
        timings[str(warm)] = {'n': len(rows), 'complete': sum(r['complete'] for r in rows), 'cache_hits': sum(r['cache_hit'] for r in rows),
            **{key: {'n': len(values), 'p50': float(np.median(values)), 'p95': float(np.quantile(values, .95))}
               for key in ('first_status_s', 'answer_arrival_s', 'total_s')
               if (values := [r[key] for r in rows if r[key] is not None and not r['recovered_request']])}}
    write_json(target / 'http-results.json', {'observations': observations, 'timings': timings, 'at': now()})
    return timings


def refusals(target):
    questions = read_json(target / 'protocol.json')['spec']['refusal_questions']
    rows = []
    with httpx.Client(base_url='http://127.0.0.1:8767', trust_env=False, timeout=300) as http:
        for i, question in enumerate(questions):
            path = target / 'refusals' / (str(i) + '.json')
            if not path.exists():
                ident = content_hash(['course-refusal-v1', target.name, i])[:32]
                response = http.post('/api/chat', json={'question': question, 'retrieval': 'course', 'request_id': ident})
                response.raise_for_status()
                answer, metadata, kind = '', {}, None
                for line in response.text.splitlines():
                    if line.startswith('event: '):
                        kind = line[7:]
                    elif line.startswith('data: '):
                        data = json.loads(line[6:])
                        if kind == 'token':
                            answer += data['text']
                        if kind == 'done':
                            metadata = data
                write_json(path, {'question': question, 'answer': answer, 'metadata': metadata, 'raw_sse': response.text,
                                  'correct_refusal': bool(metadata and '证据不足' in answer and not metadata['citations'])})
            rows.append(read_json(path))
            print('refusal', i, flush=True)
    result = {'n': len(rows), 'correct_refusals': sum(row['correct_refusal'] for row in rows),
              'label': 'constructed missing-course-hidden-test-results; separate from answerable denominator'}
    write_json(target / 'refusal-results.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run', 'report', 'http', 'refusals'))
    args = parser.parse_args()
    if args.command == 'prepare':
        print(prepare())
    else:
        parent, _, _ = frozen()
        target = parent / 'study' / read_json(parent / 'study-pointer.json')['id']
        print(http_checks(target) if args.command == 'http' else refusals(target) if args.command == 'refusals' else run(target, replay=args.command == 'report')['summaries'])
