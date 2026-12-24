"""Verify an archive in a fresh directory and exercise that copy's backend."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path, PurePosixPath
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
import zipfile

import httpx
import psutil

from backend.atomic_io import write_json
from backend.parsing import digest
from backend.store import now
from scripts.verify_full_course_graph import verify


def verify_bundle(root, archive, output, *, port=8769):
    root, archive = root.resolve(), archive.resolve()
    # Never connect to or replace an unrelated listener.
    with closing(socket.socket()) as probe:
        if probe.connect_ex(('127.0.0.1', port)) == 0:
            raise ValueError('The isolated acceptance port is occupied.')
    with tempfile.TemporaryDirectory(prefix='submission review ', dir=root / 'tmp') as temporary:
        stage = Path(temporary)
        with zipfile.ZipFile(archive) as bundle:
            manifest = json.loads(bundle.read('submission-manifest.json'))
            names = bundle.namelist()
            if len(set(names)) != len(names) or set(names) != {*manifest['files'], 'submission-manifest.json'}:
                raise ValueError('Archive entry list differs from the manifest.')
            for name in names:
                path = PurePosixPath(name)
                if path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name:
                    raise ValueError('Unsafe archive member.')
            bundle.extractall(stage)
        environment = {**os.environ, 'PYTHONPATH': str(stage), 'COURSE_DEMO_ENABLED': 'false',
            'MODEL_CALLS_ENABLED': 'false', 'EMBEDDING_CALLS_ENABLED': 'false', 'KG_EMBEDDING_CALLS_ENABLED': 'false'}
        prepared = subprocess.run([sys.executable, '-X', 'utf8', '-m', 'scripts.prepare_submission'],
            cwd=stage, env=environment, check=True, capture_output=True, text=True, encoding='utf-8')
        prepared = json.loads(prepared.stdout)
        frozen = subprocess.run([sys.executable, '-X', 'utf8', '-m', 'research.verify_bc_delivery'],
            cwd=stage, env=environment, check=True, capture_output=True, text=True, encoding='utf-8')
        frozen_bc = json.loads(frozen.stdout)
        with closing(sqlite3.connect(stage / 'data/catalog.sqlite')) as db:
            empty_history = all(db.execute('SELECT COUNT(*) FROM ' + table).fetchone()[0] == 0
                for table in ('conversations', 'messages', 'chat_runs', 'learning_bookmarks'))
            local_sources = all(Path(path).is_relative_to(stage / '课件') for path, in db.execute('SELECT path FROM documents'))
        if not empty_history or not local_sources:
            raise ValueError('Personal history remains or course paths were not rebased.')
        base_url = f'http://127.0.0.1:{port}'
        stdout = output.parent / 'staged-server.stdout.log'
        stderr = output.parent / 'staged-server.stderr.log'
        with stdout.open('wb') as out, stderr.open('wb') as err:
            process = subprocess.Popen([sys.executable, '-m', 'uvicorn', 'backend.main:app', '--host', '127.0.0.1', '--port', str(port)],
                cwd=stage, env=environment, stdout=out, stderr=err,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0)
            try:
                with httpx.Client(base_url=base_url, timeout=30, trust_env=False) as client:
                    for _ in range(60):
                        if process.poll() is not None:
                            raise RuntimeError('Staged backend exited; inspect its retained stderr log.')
                        try:
                            if client.get('/api/health').status_code == 200:
                                break
                        except httpx.HTTPError:
                            pass
                        time.sleep(.5)
                    else:
                        raise TimeoutError('Staged backend did not become healthy.')
                    graph = verify(base_url, output.parent / 'staged-graph-http.json')
                    additional = {}
                    for route in ('/api/documents', '/api/research/bc-review', '/api/release-review', '/api/course-rounds/dataset/latest',
                                  '/api/research/live-pilot', '/api/research/evidence-selection', '/api/research/hotpot-model',
                                  '/api/research/graph-context', '/api/research/autonomous', '/api/research/chronology',
                                  '/api/research/reader-confirmation', '/api/research/large-local', '/api/research/completion',
                                  '/api/research/diagnostics', '/api/course-numeric/report', '/api/chapters'):
                        response = client.get(route)
                        response.raise_for_status()
                        additional[route] = response.json() if 'application/json' in response.headers.get('content-type', '') else {
                            'content_type': response.headers.get('content-type'), 'bytes': len(response.content)}
                    bc = additional['/api/research/bc-review']
                    if any(bc[name]['state'] != 'finished' for name in ('audit', 'packing', 'reader')):
                        raise ValueError('Frozen B+C research is not available in the extracted copy.')
                    demo = client.get('/api/course-demo/status').json()
                    if demo['enabled']:
                        raise ValueError('Offline review unexpectedly enabled model inference.')
            finally:
                # Windows venv python can be a launcher with a real Python child.
                # Stop this exact process family before removing the owned stage.
                try:
                    workers = psutil.Process(process.pid).children(recursive=True)
                except psutil.NoSuchProcess:
                    workers = []
                for worker in reversed(workers):
                    try:
                        worker.terminate()
                    except psutil.NoSuchProcess:
                        pass
                if process.poll() is None:
                    process.terminate()
                process.wait(timeout=15)
                psutil.wait_procs(workers, timeout=15)
        result = {'passed': True, 'archive_sha256': digest(archive), 'archive_bytes': archive.stat().st_size,
            'graph_id': graph['graph_id'], 'graph_checks': len(graph['checks']), 'prepared': prepared,
            'private_history_removed': empty_history, 'rebased_source_paths': local_sources,
            'frozen_bc_finished': True, 'offline_model_calls_enabled': False,
            'frozen_bc_recomputed': {k: frozen_bc[k] for k in ('audit_reviews', 'reader_answers', 'reader_grades', 'packing_answers', 'old_frozen_files')},
            'additional_routes': list(additional), 'at': now(),
            'environment': 'Fresh archive extraction; original Python dependencies reused; extracted source imported via isolated cwd/PYTHONPATH'}
    write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--port', type=int, default=8769)
    parser.add_argument('--output', type=Path, default=Path('data/acceptance/full-course-graph/submission-verification.json'))
    args = parser.parse_args()
    print(json.dumps(verify_bundle(Path(__file__).resolve().parents[1], args.archive, args.output, port=args.port), ensure_ascii=False))
