"""Same-question warm-answer measurements after immediate checking events and preview caching."""
import json
import time

import httpx
import numpy as np

from research.course_rounds import frozen, read_json
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def check():
    parent, _, _ = frozen()
    study = parent / 'study' / read_json(parent / 'study-pointer.json')['id']
    cases = read_json(study / 'performance-questions.json')
    spec = {'questions_sha256': content_hash(cases), 'cache_condition': 'same-question model-response cache warm',
            'code_sha256': {name: sha256(ROOT / name) for name in ('backend/main.py', 'backend/chat_runs.py', 'research/course_feedback_check.py')}}
    target = parent / 'feedback' / content_hash(spec)[:24]
    if not (target / 'protocol.json').exists():
        write_json(target / 'protocol.json', {'spec': spec, 'at': now()})
    rows = []
    with httpx.Client(base_url='http://127.0.0.1:8767', trust_env=False, timeout=180) as http:
        for case in cases:
            path = target / 'raw' / (case['id'] + '.json')
            if not path.exists():
                ident = content_hash([target.name, case['id']])[:32]
                began = time.perf_counter()
                events, stage, first = [], None, None
                with http.stream('POST', '/api/chat', json={'question': case['question'], 'retrieval': 'course', 'request_id': ident}) as response:
                    response.raise_for_status()
                    for line in response.iter_lines():
                        if line.startswith('event: '):
                            stage = line[7:]
                        elif line.startswith('data: '):
                            data = json.loads(line[6:])
                            events.append({'event': stage, 'data': data})
                            if stage == 'status' and first is None:
                                first = time.perf_counter() - began
                write_json(path, {'events': events, 'first_status_s': first, 'total_s': time.perf_counter() - began})
            row = read_json(path)
            done = next(r['data'] for r in row['events'] if r['event'] == 'done')
            if done.get('api_execution_version') != 'durable-course-v2' or not done['answer_cache_hit']:
                raise ValueError('Warm-condition or API-version mismatch')
            image_times = []
            for source in done['citations']:
                url = f"/api/documents/{source['document_id']}/pages/{source['page_start']}/image"
                initial = http.get(url)
                initial.raise_for_status()
                step = time.perf_counter()
                cached = http.get(url)
                cached.raise_for_status()
                cached_s = time.perf_counter() - step
                conditional = http.get(url, headers={'If-None-Match': cached.headers['etag']})
                assert initial.content == cached.content and conditional.status_code == 304
                image_times.append(cached_s)
            rows.append({'id': case['id'], 'first_status_s': row['first_status_s'], 'total_s': row['total_s'], 'cached_image_s': image_times})
    summaries = {key: {'n': len(values), 'p50': float(np.median(values)), 'p95': float(np.quantile(values, .95))}
        for key in ('first_status_s', 'total_s', 'cached_image_s')
        if (values := [v for r in rows for v in (r[key] if isinstance(r[key], list) else [r[key]])])}
    result = {'n': len(rows), 'summaries': summaries, 'rows': rows, 'at': now()}
    write_json(target / 'results.json', result)
    write_json(parent / 'feedback-pointer.json', {'id': target.name})
    print(summaries)


if __name__ == '__main__':
    check()
