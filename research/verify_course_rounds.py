"""Recompute the course comparison and audit local inference and protected data."""

import importlib.metadata
import json
import sqlite3
from collections import Counter
from unittest.mock import patch

import httpx

from research.course_rounds import frozen, read_json
from research.course_study_serialization import main as replay_comparison
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


ENDPOINTS = {'llm': 'http://127.0.0.1:8777/v1/chat/completions',
             'embedding': 'http://127.0.0.1:8779/v1/embeddings'}


def audit_ledger(path, window=None):
    with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as db:
        rows = db.execute('SELECT id,kind,state,input_reserve,output_reserve,receipt_sha256 FROM requests').fetchall()
    summary = Counter()
    dates = []
    for ident, kind, state, inputs, outputs, checksum in rows:
        receipt = path.parent / 'requests' / (ident + '.json')
        if not receipt.is_file():
            if state == 'reserved' and window is None:
                summary.update({'unknown': 1, 'requests': 1, kind: 1,
                                'reserved_input_tokens': inputs, 'reserved_output_tokens': outputs})
                continue
            raise ValueError(f'Receipt missing or date unknown: {receipt}')
        row = read_json(receipt)
        started = row['started_at']
        if window and not window['start'] <= started <= window['end']:
            continue
        if (sha256(receipt) != checksum or row['paid_api'] or row['endpoint'] != ENDPOINTS[kind]
                or content_hash([row['endpoint'], row['request_json']]) != ident):
            raise ValueError(f'Invalid local receipt: {receipt}')
        dates.append(started)
        summary.update({'requests': 1, kind: 1, state: 1})
        if state == 'success':
            usage = row['response_json']['usage']
            if (usage['prompt_tokens'], usage.get('completion_tokens', 0)) != (inputs, outputs):
                raise ValueError(f'Tokens differ from provider usage: {receipt}')
            summary.update({'input_tokens': inputs, 'output_tokens': outputs})
        else:
            summary.update({'reserved_input_tokens': inputs, 'reserved_output_tokens': outputs})
    caps = read_json(path.parent / 'caps.json')
    for field, used in zip(('requests', 'input_tokens', 'output_tokens'),
                           (len(rows), sum(row[3] for row in rows), sum(row[4] for row in rows)), strict=True):
        if used > caps[field]:
            raise ValueError(f'Exceeded local {field} cap: {path}')
    return {'usage': dict(summary), 'first': min(dates, default=None), 'last': max(dates, default=None), 'caps': caps}


def case_breakdown(study, results):
    cases = {row['id']: row for row in read_json(study / 'questions.json')}
    groups = {}
    records = []
    for result in results['observations']:
        case = cases[result['id']]
        method = result['method']
        answer = read_json(study / 'answers' / f"{case['id']}-{method}.json")
        reference = {(source['document_id'], source['page_start'])
                     for point in case['points'] for source in [case['sources'][point['source']]]}
        packed = {(source['document_id'], source['page_start']) for source in answer.get('evidence', [])}
        if result['error']:
            category = 'execution_error'
        elif result['joint_proxy'] == 1:
            category = 'all_points_and_pages'
        elif not reference <= packed:
            category = 'missing_reference_in_packed_context'
        elif not result['all_reference_pages']:
            category = 'reference_packed_but_not_cited'
        else:
            category = 'reference_cited_but_keyword_missing'
        groups.setdefault(case['type'], {}).setdefault(method, Counter()).update([category])
        records.append({'id': case['id'], 'type': case['type'], 'method': method, 'category': category,
                        'proxy': result['joint_proxy'], 'reference_pages': sorted(reference), 'packed_pages': sorted(packed)})
    return {'interpretation': 'Descriptive keyword and reference-page diagnostics. Alternative valid evidence may be present.',
            'by_type': groups, 'cases': records}


def verify():
    parent, _, _ = frozen()
    study_id = read_json(parent / 'study-pointer.json')['id']
    study = parent / 'study' / study_id
    initial = read_json(study / 'results.json')
    catalog_id = read_json(parent / 'catalog-pointer.json')['id']
    catalog = parent / 'catalog' / catalog_id
    if sha256(catalog / 'dataset.json') != read_json(catalog / 'manifest.json')['dataset_sha256']:
        raise ValueError('Frozen catalog changed')
    before = {path: sha256(path) for path in parent.rglob('ledger.sqlite')}
    with patch.object(httpx.Client, 'post', side_effect=AssertionError('Replay cannot send inference requests')):
        replay_comparison(replay=True)
    replayed = read_json(study / 'results.json')
    for key in ('summaries', 'comparisons', 'observations', 'usage'):
        if replayed[key] != initial[key]:
            raise ValueError(f'Frozen comparison differs on replay: {key}')
    if before != {path: sha256(path) for path in parent.rglob('ledger.sqlite')}:
        raise ValueError('Replay changed inference ledgers')
    write_json(study / 'error-breakdown.json', case_breakdown(study, replayed))
    ledgers = {str(path.relative_to(ROOT)): audit_ledger(path) for path in before}
    window_path = parent / 'request-window.json'
    if not window_path.exists():
        start = min(row['first'] for row in ledgers.values() if row['first'])
        write_json(window_path, {'start': start, 'end': now()})
    window = read_json(window_path)
    web = {str(path.relative_to(ROOT)): audit_ledger(path, window)
           for group in ('answers', 'query_inference')
           for path in (ROOT / 'data/course_text' / group).rglob('ledger.sqlite')}
    baseline = read_json(ROOT / 'research/rectification/baseline.json')['protected_files']
    for name, checksum in baseline.items():
        if sha256(ROOT / name) != checksum:
            raise ValueError(f'Protected file changed: {name}')
    if sha256(ROOT / '.env') != read_json(ROOT / 'research/answer_quality/integrity-before.json')['env_sha256']:
        raise ValueError('Environment file changed')
    usage = Counter()
    for row in (*ledgers.values(), *web.values()):
        usage.update(row['usage'])
    chapters = {}
    for chapter, folder in ((7, 'chapters/7'), (10, 'chapters_v2/10')):
        checks = read_json(parent / folder / 'checks-v2.json')['observations']
        chapters[chapter] = {mode: {'n': sum(r['mode'] == mode for r in checks),
                                    'hits': sum(r['mode'] == mode and r['hit'] for r in checks)}
                             for mode in ('naive', 'local', 'global', 'hybrid', 'mix')}
    samples = read_json(parent / 'resource-samples.json')['samples']
    output = {'at': now(), 'study_id': study_id, 'catalog_id': catalog_id, 'request_window': window,
              'comparison_replayed_with_post_blocked': True, 'protected_files_verified': len(baseline),
              'environment_file_unchanged': True, 'paid_api_requests': 0, 'usage_total': dict(usage),
              'experiment_ledgers': ledgers, 'web_ledgers': web, 'chapter_reference_hits': chapters,
              'lightrag_version': importlib.metadata.version('lightrag-hku'),
              'hardware_sample': {'n': len(samples), 'scope': 'whole machine, sampled at roughly 2s intervals',
                                  'peak_cpu_percent': max(r['cpu_percent'] for r in samples),
                                  'peak_ram_percent': max(r['system_memory_percent'] for r in samples),
                                  'peak_gpu_mib': max(int(r['gpu_csv'].split(',')[-2]) for r in samples if r['gpu_csv'])}}
    write_json(parent / 'acceptance-audit.json', output)
    return output


if __name__ == '__main__':
    report = verify()
    print(json.dumps({key: report[key] for key in ('usage_total', 'chapter_reference_hits', 'hardware_sample')}, ensure_ascii=False))
