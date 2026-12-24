"""Read-only loopback checks for real course status, PDF bytes and page previews."""

import argparse
import hashlib
import math
import statistics
import time
from collections import defaultdict
from datetime import datetime, timezone

import httpx
import pymupdf

from backend.course_demo import read
from research.claim_calibration import OUT
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def digest(data):
    return hashlib.sha256(data).hexdigest()


def latency(rows):
    seconds = sorted(row['seconds'] for row in rows)
    return {'n': len(seconds), 'passed': sum(row['passed'] for row in rows),
            'p50_ms': round(statistics.median(seconds) * 1000, 2),
            'p95_nearest_rank_ms': round(seconds[math.ceil(0.95 * len(seconds)) - 1] * 1000, 2)}


def run(port):
    frozen = OUT / read(OUT / 'pointer.json')['id']
    cases = read(frozen / 'cases.json')
    index_id = read(frozen / 'protocol.json')['spec']['index']
    pages = {(case['source']['document_id'], case['source']['page_start']): case for case in cases}
    observations = defaultdict(list)
    documents = {}
    started = now()
    with httpx.Client(base_url=f'http://127.0.0.1:{port}', trust_env=False, timeout=12, follow_redirects=False) as client:
        def measure(group, route, check):
            began = time.perf_counter()
            row = {'path': route, 'passed': False}
            try:
                response = client.get(route)
                row.update(seconds=time.perf_counter() - began, status=response.status_code, bytes=len(response.content))
                row['passed'] = bool(check(response))
            except (httpx.HTTPError, ValueError, RuntimeError, KeyError, IndexError, TypeError) as error:
                row.setdefault('seconds', time.perf_counter() - began)
                row['error'] = type(error).__name__
            observations[group].append(row)

        # Verify the service returns the original PDF with the checksum stored in the local catalog.
        response = client.get('/api/documents')
        response.raise_for_status()
        catalog = {doc['id']: doc for doc in response.json()}
        for doc_id in sorted({doc_id for doc_id, _ in pages}):
            def check_file(response):
                if response.status_code != 200 or response.headers.get('content-type') != 'application/pdf':
                    return False
                with pymupdf.open(stream=response.content, filetype='pdf') as pdf:
                    if len(pdf) != catalog[doc_id]['page_count']:
                        return False
                if digest(response.content) != catalog[doc_id]['sha256']:
                    return False
                documents[doc_id] = response.content
                return True

            measure('original_pdf', f'/api/documents/{doc_id}/file', check_file)

        def check_preview(response, expected):
            if response.status_code != 200 or response.headers.get('content-type') != 'image/png':
                return False
            rendered = pymupdf.Pixmap(response.content)
            return (rendered.width, rendered.height, digest(rendered.samples)) == expected

        expected = {}
        for doc_id, page in pages:
            if doc_id in documents:
                with pymupdf.open(stream=documents[doc_id], filetype='pdf') as pdf:
                    pixmap = pdf.load_page(page - 1).get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4), alpha=False)
                    expected[doc_id, page] = (pixmap.width, pixmap.height, digest(pixmap.samples))
        for iteration in range(3):
            for doc_id, page in pages:
                route = f'/api/documents/{doc_id}/pages/{page}/image'
                group = 'preview_first_in_run' if iteration == 0 else 'preview_repeat'
                measure(group, route, lambda response: check_preview(response, expected.get((doc_id, page))))

        for doc_id in documents:
            for invalid in (0, catalog[doc_id]['page_count'] + 1):
                measure('invalid_page', f'/api/documents/{doc_id}/pages/{invalid}/image',
                        lambda response: response.status_code == 404)

        def check_status(response):
            if response.status_code != 200:
                return False
            state = response.json()
            return state['course_demo']['index_id'] == index_id and state['graph_query_available'] is True

        for _ in range(20):
            measure('model_status', '/api/models/status', check_status)

    result = {'started_at': started, 'finished_at': now(), 'port': port, 'source_controls': frozen.name,
              'checks': sum(map(len, observations.values())), 'model_requests': 0,
              'script_sha256': sha256(ROOT / 'research/course_service_check.py'),
              'summary': {name: latency(rows) for name, rows in observations.items()}, 'observations': observations,
              'notes': 'Read-only local HTTP on a running server. First seen in this run is not a cold start. '
                       'Wall time includes client transfer, not PDF validation or browser rendering.'}
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    path = ROOT / 'research/course_service_checks' / f'{stamp}.json'
    write_json(path, result)
    print(path)
    for name, value in result['summary'].items():
        print(name, value)
    return all(group['passed'] == group['n'] for group in result['summary'].values())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8767)
    raise SystemExit(0 if run(parser.parse_args().port) else 1)
