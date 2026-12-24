"""Audit first-stage sources and local receipts; replay saved results without POST."""

import asyncio
import importlib.metadata
import json
import sqlite3
from unittest.mock import patch

import httpx

from research.full_course_answer_pilot import OUT, read_json, run
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.role_pair_recovery import complete


def ledger(folder, since=None, until=None):
    with sqlite3.connect((folder / 'ledger.sqlite').as_uri() + '?mode=ro', uri=True) as db:
        rows = db.execute('SELECT id,kind,state,receipt_sha256 FROM requests').fetchall()
    selected, starts = [], []
    for key, kind, state, checksum in rows:
        path = folder / 'requests' / (key + '.json')
        receipt = read_json(path)
        if since is not None and receipt['started_at'] < since or until is not None and receipt['started_at'] > until:
            continue
        if sha256(path) != checksum or state != 'success':
            raise ValueError('Incomplete or changed local receipt: ' + str(path))
        if content_hash([receipt['endpoint'], receipt['request_json']]) != key or receipt['paid_api']:
            raise ValueError('Local request hash differs')
        expected = {'llm': 'http://127.0.0.1:8777/v1/chat/completions',
                    'embedding': 'http://127.0.0.1:8779/v1/embeddings'}
        if receipt['endpoint'] != expected[kind]:
            raise ValueError('Unexpected model endpoint')
        starts.append(receipt['started_at'])
        selected.append(receipt)
    return {'requests': len(selected), 'total_ledger_requests': len(rows),
            'input_tokens': sum(r['response_json']['usage']['prompt_tokens'] for r in selected),
            'output_tokens': sum(r['response_json']['usage'].get('completion_tokens', 0) for r in selected),
            'earliest': min(starts, default=None), 'paid_api_requests': 0}


def verify():
    versions, folders = {}, []
    for target in OUT.iterdir():
        protocol = target / 'protocol.json'
        if not protocol.is_file():
            continue
        spec = read_json(protocol)['spec']
        if content_hash(spec)[:24] != target.name:
            raise ValueError('Prototype protocol hash differs')
        for name, checksum in spec['code_sha256'].items():
            snapshot = target / 'code_snapshot' / name
            if not snapshot.is_file() and sha256(ROOT / name) == checksum:
                snapshot.parent.mkdir(parents=True, exist_ok=True)
                snapshot.write_bytes((ROOT / name).read_bytes())
            if sha256(snapshot) != checksum:
                raise ValueError('Archived prototype code differs: ' + name)
        native = [target / 'reader/inference', target / 'embedding_inference']
        folders.extend(native)
        versions[target.name] = {str(p.relative_to(ROOT)): ledger(p) for p in native}
    began = min(row['earliest'] for group in versions.values() for row in group.values())
    window_path = OUT / 'request-window.json'
    if not window_path.exists():
        write_json(window_path, {'start': began, 'end': now(), 'web_ledgers': [str(path.parent.relative_to(ROOT))
                   for base in ('answers', 'query_inference')
                   for path in (ROOT / 'data/course_text' / base).rglob('ledger.sqlite')]})
    window = read_json(window_path)
    if window['start'] != began:
        raise ValueError('Model usage window changed')
    role_id = read_json(ROOT / 'research/role_pair_study/pointer.json')['id']
    role_folder = ROOT / 'research/role_pair_study' / role_id / 'inference'
    folders.append(role_folder)
    role_usage = ledger(role_folder)
    web = {}
    for name in window['web_ledgers']:
        folder = ROOT / name
        folders.append(folder)
        web[name] = ledger(folder, began, window['end'])
    before = {str(p): ledger(p, until=window['end'])['total_ledger_requests'] for p in folders}
    with patch.object(httpx.Client, 'post', side_effect=AssertionError('Replay must not POST')):
        current = OUT / read_json(OUT / 'pointer.json')['id']
        course = asyncio.run(run(current, replay=True))
        role = complete(replay=True)
    after = {str(p): ledger(p, until=window['end'])['total_ledger_requests'] for p in folders}
    if before != after:
        raise ValueError('Replay added requests')
    baseline = read_json(ROOT / 'research/rectification/baseline.json')['protected_files']
    changed = [name for name, checksum in baseline.items() if not (ROOT / name).is_file() or sha256(ROOT / name) != checksum]
    if changed:
        raise ValueError('Protected course data changed: ' + repr(changed))
    env_unchanged = sha256(ROOT / '.env') == read_json(ROOT / 'research/answer_quality/integrity-before.json')['env_sha256']
    if not env_unchanged:
        raise ValueError('Environment configuration changed')
    all_usage = [row for group in versions.values() for row in group.values()] + [role_usage] + list(web.values())
    result = {'at': now(), 'round_started_at': began, 'round_finished_at': window['end'],
              'request_window_sha256': sha256(window_path), 'protected_files': len(baseline), 'protected_mismatches': changed,
              'env_unchanged': env_unchanged, 'versions': versions, 'role_id': role_id, 'role_usage': role_usage,
              'web_usage_since_start': web,
              'usage_total': {key: sum(row[key] for row in all_usage) for key in ('requests', 'input_tokens', 'output_tokens', 'paid_api_requests')},
              'post_blocked_replay_added_requests': 0, 'full_course_id': course['id'],
              'role_gate_passed': role['passes_gate'],
              'lightrag_version': importlib.metadata.version('lightrag-hku'),
              'code_sha256': {name: sha256(ROOT / name) for name in (
                  'backend/main.py', 'backend/course_answer.py', 'backend/source_focus.py',
                  'frontend/src/main.tsx', 'frontend/src/RetrievalControls.tsx', 'frontend/src/SourceViewer.tsx',
                  'frontend/src/GraphWorkspace.tsx', 'frontend/src/ResearchWorkspace.tsx',
                  'frontend/src/NumericCourseStudy.tsx', 'frontend/src/CourseDesignStudy.tsx',
                  'frontend/src/style.css', 'research/verify_full_course_stage1.py')}}
    write_json(OUT / 'completion.json', result)
    return result


if __name__ == '__main__':
    result = verify()
    print(json.dumps({key: result[key] for key in ('usage_total', 'protected_files', 'env_unchanged', 'role_gate_passed')}, ensure_ascii=False))
