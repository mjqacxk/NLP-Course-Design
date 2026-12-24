"""Confirm the frozen evidence-order policy on four different source documents."""

import argparse
import asyncio
import json
import sqlite3
from collections import Counter
from contextlib import closing

from research.four_domain_evidence_priority import (
    BUDGET, METHODS, PARENT, SYSTEM, evidence_for, generate, messages, read, score,
)
from research.four_domain_mini import DOMAINS, MiniSession, build, require_model, retrieve
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock

CAPS = {'requests': 200, 'input_tokens': 1_638_400, 'output_tokens': 100_000}
REPORT = ROOT / 'research/evidence_source_check'
CASES = ROOT / 'research/evidence_source_cases.json'


def freeze():
    old = read(PARENT / 'sources.json')
    excluded = {row['document']['id'] for docs in old.values() for row in docs}
    pointer = read(ROOT / 'research/completion/full_corpus_pointer.json')
    corpus = ROOT / pointer['folder']
    manifest = read(corpus / 'manifest.json')
    if sha256(corpus / 'chunks.sqlite') != manifest['chunks_sqlite_sha256']:
        raise ValueError('Source corpus changed')
    sources = {}
    with closing(sqlite3.connect((corpus / 'chunks.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        for domain in DOMAINS:
            docs = db.execute('SELECT * FROM documents WHERE domain=?', (domain,)).fetchall()
            doc = min((row for row in docs if row['id'] not in excluded),
                      key=lambda row: content_hash(['evidence-source-check-v1', row['id']]))
            rows = [dict(row) for row in db.execute(
                'SELECT * FROM chunks WHERE document_id=? ORDER BY start_token', (doc['id'],))]
            pairs = [(a, b) for a, b in zip(rows[1:-1], rows[2:-1])
                     if all(row['end_token'] - row['start_token'] == 1200 for row in (a, b))]
            pair = min(pairs, key=lambda rows: content_hash(['evidence-source-check-v1', rows[0]['id']]))
            if sha256(ROOT / doc['path']) != doc['sha256']:
                raise ValueError('Source document changed')
            sources[domain] = [{'document': dict(doc), 'chunks': pair}]
    source_ids = {row['document']['id'] for docs in sources.values() for row in docs}
    source_hashes = {row['document']['sha256'] for docs in sources.values() for row in docs}
    old_hashes = {row['document']['sha256'] for docs in old.values() for row in docs}
    if source_ids & excluded or source_hashes & old_hashes:
        raise ValueError('Source overlap with the preceding small experiment')
    spec = {
        'design': 'Fixed prior evidence-order policy, different source documents from the same four domains',
        'parent': PARENT.name, 'excluded_documents': sorted(excluded), 'sources_sha256': content_hash(sources),
        'candidate': 'original_first unchanged from the preceding twelve-question experiment',
        'reference_labeling': 'agent-authored short-answer cases with literal original-text anchors',
        'cases_per_domain': 2, 'methods': METHODS, 'prompt': SYSTEM, 'evidence_budget': BUDGET,
        'max_answer_tokens': 128, 'caps': CAPS, 'paid_api_requests_cap': 0,
        'runtime_spec_sha256': sha256(ROOT / 'data/local_runtime/runtime_spec.json'),
        'embedding_spec_sha256': sha256(ROOT / 'research/completion/local_embedding_spec.json'),
        'code_sha256': {name: sha256(ROOT / name) for name in (
            'research/evidence_source_check.py', 'research/four_domain_evidence_priority.py',
            'research/four_domain_mini.py', 'research/local_graph_runtime.py')},
    }
    folder = ROOT / 'data/reproduction_local/evidence_source_check' / content_hash(spec)[:24]
    if not (folder / 'protocol.json').exists():
        write_json(folder / 'sources.json', sources)
        write_json(folder / 'protocol.json', {'id': folder.name, 'spec': spec, 'frozen_at': now()})
    elif content_hash(read(folder / 'sources.json')) != spec['sources_sha256']:
        raise ValueError('Frozen source selection changed')
    write_json(REPORT / 'pointer.json', {'id': folder.name, 'folder': folder.relative_to(ROOT).as_posix()})
    return folder, sources


def freeze_cases(folder, sources):
    from lightrag.utils_pipeline import make_custom_chunk_id

    cases = read(CASES)
    if Counter(row['domain'] for row in cases) != dict.fromkeys(DOMAINS, 2):
        raise ValueError('Exactly two cases per domain required')
    for case in cases:
        anchor = ' '.join(case['anchor'].split())
        case['gold_chunks'] = sorted(make_custom_chunk_id(doc['document']['id'], row['content'])
                                    for doc in sources[case['domain']] for row in doc['chunks']
                                    if anchor in ' '.join(row['content'].split()))
        if not case['gold_chunks']:
            raise ValueError('Missing literal source anchor: ' + case['id'])
    output = folder / 'cases.json'
    if not output.exists():
        write_json(output, {'cases': cases, 'case_sha256': content_hash(cases), 'frozen_at': now()})
    elif content_hash(cases) != read(output)['case_sha256']:
        raise ValueError('Frozen cases changed')
    return cases


def summarize(folder, cases):
    totals = {method: Counter() for method in METHODS}
    pairs = Counter()
    records = {}
    for case in cases:
        path = folder / case['domain'] / 'answers' / case['id']
        results = {}
        for method in METHODS:
            result = read(path / (method + '.json'))
            raw = read(path / ('naive_retrieval.json' if method == 'naive' else 'hybrid_retrieval.json'))
            if result['evidence'] != evidence_for(raw, method):
                raise ValueError('Evidence packing differs from the frozen candidate')
            results[method] = score(case, result)
            totals[method].update(results[method])
        old, new = [results[method]['grounded_answer'] for method in ('hybrid', 'original_first')]
        pairs['same' if old == new else 'gains' if new else 'losses'] += 1
        records[case['id']] = results
    return {'totals': totals, 'paired_grounded_answer': pairs, 'per_case': records}


async def run(folder, sources, cases):
    require_model(8777, 'qwen3-4b-q4km')
    require_model(8779, 'bge-m3-fp16-local')
    client = MiniSession(folder / 'inference', caps=CAPS)
    from research.local_graph_runtime import make_rag

    for domain in DOMAINS:
        await build(folder, domain, sources[domain], client)
        rag = make_rag(folder / domain / 'graph', domain, client)
        await rag.initialize_storages()
        try:
            for case in (row for row in cases if row['domain'] == domain):
                task = folder / domain / 'answers' / case['id']
                candidates = {}
                for mode in ('naive', 'hybrid'):
                    path = task / (mode + '_retrieval.json')
                    if not path.exists():
                        write_json(path, await retrieve(rag, case['question'], mode))
                    candidates[mode] = read(path)
                for method in sorted(METHODS, key=lambda key: content_hash([case['id'], key])):
                    path = task / (method + '.json')
                    if path.exists():
                        continue
                    raw = candidates['naive' if method == 'naive' else 'hybrid']
                    evidence = evidence_for(raw, method)
                    result = await generate(client, case['question'], evidence) if raw.get('status') == 'success' else {
                        'state': 'retrieval_failed', 'evidence': evidence}
                    write_json(path, result)
                print(domain, case['id'], 'complete', flush=True)
        finally:
            await rag.finalize_storages()
    result = {'id': folder.name, 'cases': len(cases), **summarize(folder, cases), 'usage': client.stats(),
              'completed_at': now()}
    write_json(folder / 'results.json', result)
    write_json(REPORT / 'results.json', result)
    return result


def verify(folder, sources, cases):
    import tiktoken

    result = read(folder / 'results.json')
    if summarize(folder, cases) != {key: result[key] for key in ('totals', 'paired_grounded_answer', 'per_case')}:
        raise ValueError('Recomputed scores differ')
    spec = read(folder / 'protocol.json')['spec']
    if content_hash(sources) != spec['sources_sha256']:
        raise ValueError('Source selection differs')
    encoder = tiktoken.get_encoding('cl100k_base')
    with closing(sqlite3.connect((folder / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        rows = db.execute('SELECT id,state,receipt_sha256 FROM requests').fetchall()
    responses = {}
    for key, state, digest in rows:
        path = folder / 'inference/requests' / (key + '.json')
        if state != 'success' or sha256(path) != digest:
            raise ValueError('An inference response is incomplete or changed')
        receipt = read(path)
        if receipt['kind'] == 'llm' and receipt['request_json']['messages'][0]['content'] == SYSTEM:
            responses[content_hash(receipt['request_json']['messages'])] = json.loads(
                receipt['response_json']['choices'][0]['message']['content'])
    verified = 0
    for case in cases:
        original = read(folder / case['domain'] / 'graph' / case['domain'] / 'kv_store_text_chunks.json')
        for method in METHODS:
            answer = read(folder / case['domain'] / 'answers' / case['id'] / (method + '.json'))
            if answer['state'] != 'completed':
                continue
            if len(encoder.encode(json.dumps(answer['evidence']), disallowed_special=())) > BUDGET:
                raise ValueError('Context exceeds the unchanged token cap')
            for evidence in answer['evidence']:
                if evidence['kind'] == 'original_chunk' and (
                        original[evidence['data']['chunk_id']]['content'] != evidence['data']['content']):
                    raise ValueError('Evidence differs from its original source chunk')
            expected = responses[content_hash(messages(case['question'], answer['evidence']))]
            if expected != {key: answer[key] for key in ('answer', 'citations')}:
                raise ValueError('Answer differs from its original model response')
            verified += 1
    record = {'id': folder.name, 'new_source_documents': 4, 'overlap_with_previous_source_documents': 0,
              'answers_matched_to_requests': verified, 'response_hashes_verified': len(rows),
              'scores_recomputed': True, 'paid_api_requests': 0, 'verified_at': now()}
    write_json(folder / 'verification.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run', 'verify'))
    args = parser.parse_args()
    folder, sources = freeze()
    if args.phase == 'prepare':
        print(folder)
        return
    cases = freeze_cases(folder, sources)
    with run_lock(folder):
        result = asyncio.run(run(folder, sources, cases)) if args.phase == 'run' else verify(folder, sources, cases)
    print(json.dumps({key: value for key, value in result.items() if key != 'per_case'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
