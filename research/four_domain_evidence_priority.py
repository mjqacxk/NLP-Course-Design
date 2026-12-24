"""Test an original-text reservation in LightRAG's answer context."""

import argparse
import asyncio
import copy
import json
import re
import shutil
import sqlite3
import unicodedata
from collections import Counter
from contextlib import closing

import tiktoken

from research.four_domain_mini import DOMAINS, make_rag, read, require_model, retrieve
from research.local_reproduction_client import ANSWER_SCHEMA
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_local_study import pack_evidence
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock

PARENT = ROOT / 'data/reproduction_local/four_domain_mini/20347c1eb0b138128003a517'
REPORT = ROOT / 'research/four_domain_evidence_priority'
CASES = ROOT / 'research/four_domain_evidence_cases.json'
METHODS = ('naive', 'hybrid', 'original_first')
BUDGET = 3000
CAPS = {'requests': 150, 'input_tokens': 1_228_800, 'output_tokens': 70_000}
SYSTEM = ('Use only the supplied evidence. Give a short factual answer, at most 25 words. '
          'When asked for numbers, preserve units and the requested order. '
          'Cite only supporting evidence IDs, using the citations field. '
          'If evidence is insufficient, answer INSUFFICIENT and cite nothing.')


def norm(value):
    value = unicodedata.normalize('NFKC', value).casefold()
    value = re.sub(r'(?<=\d)[, ](?=\d{3}(?:\D|$))', '', value)
    return ' '.join(re.findall(r'\w+', value))


def source_first(raw):
    data = raw.get('data', {})
    evidence = pack_evidence({'data': {'chunks': data.get('chunks', [])}}, cap=BUDGET)
    graph = pack_evidence({'data': {k: data.get(k, []) for k in ('entities', 'relationships')}}, cap=BUDGET)
    encoder = tiktoken.get_encoding('cl100k_base')
    for item in graph:
        trial = evidence + [item]
        if len(encoder.encode(json.dumps(trial), disallowed_special=())) <= BUDGET:
            evidence.append(item)
    return evidence


def evidence_for(raw, method):
    return source_first(raw) if method == 'original_first' else pack_evidence(raw, cap=BUDGET)


def graph_files(domain):
    return sorted((PARENT / domain / 'graph').rglob('*.json')) + sorted(
        (PARENT / domain / 'graph').rglob('*.graphml'))


def freeze():
    prior = read(PARENT / 'protocol.json')
    old_questions = {norm(row['question']) for rows in read(PARENT / 'questions.json')['domains'].values() for row in rows}
    cases = read(CASES)
    counts = Counter(row['domain'] for row in cases)
    if counts != dict.fromkeys(DOMAINS, 3) or len({row['id'] for row in cases}) != 12:
        raise ValueError('Three distinct cases per domain required')
    for row in cases:
        path = PARENT / row['domain'] / 'graph' / row['domain'] / 'kv_store_text_chunks.json'
        anchor = ' '.join(row['anchor'].split())
        row['gold_chunks'] = sorted(k for k, value in read(path).items() if anchor in ' '.join(value['content'].split()))
        if not row['gold_chunks'] or norm(row['question']) in old_questions:
            raise ValueError('Missing source anchor or overlap with prior questions: ' + row['id'])
    spec = {'parent': PARENT.name, 'parent_protocol_sha256': sha256(PARENT / 'protocol.json'),
            'index_files': {f.relative_to(PARENT).as_posix(): sha256(f) for domain in DOMAINS for f in graph_files(domain)},
            'case_sha256': content_hash(cases), 'methods': METHODS, 'model': prior['spec']['model'],
            'embedding': prior['spec']['embedding'], 'query': prior['spec']['query'],
            'budget': BUDGET, 'max_output': 128, 'prompt': SYSTEM, 'caps': CAPS,
            'comparison': 'same hybrid retrieval for both variants; reserve original chunks before graph summaries',
            'primary': 'all required answer phrases and a cited original chunk containing the frozen answer anchor',
            'scope': 'new questions on same previously used source chunks, manually anchored by the coding agent',
            'source_independent': False, 'paid_api_requests_cap': 0,
            'code_sha256': {f: sha256(ROOT / f) for f in ('research/four_domain_evidence_priority.py',
                'research/four_domain_mini.py', 'research/paper_local_study.py')}}
    folder = ROOT / 'data/reproduction_local/evidence_priority' / content_hash(spec)[:24]
    if not (folder / 'protocol.json').exists():
        write_json(folder / 'cases.json', cases)
        write_json(folder / 'protocol.json', {'id': folder.name, 'spec': spec, 'frozen_at': now()})
    elif read(folder / 'cases.json') != cases:
        raise ValueError('Frozen case file differs')
    write_json(REPORT / 'pointer.json', {'id': folder.name, 'folder': folder.relative_to(ROOT).as_posix()})
    return folder, cases


def development_replay(folder):
    counts = {method: Counter() for method in ('hybrid', 'original_first')}
    for domain in DOMAINS:
        for path in sorted((PARENT / domain / 'outcomes').glob('*/lightrag.json')):
            raw = read(path)['retrieval']
            for method, stats in counts.items():
                evidence = evidence_for(raw, method)
                originals = sum(row['kind'] == 'original_chunk' for row in evidence)
                stats.update(questions=1, original_blocks=originals, two_blocks=originals >= 2,
                             graph_retained=any(row['kind'] != 'original_chunk' for row in evidence))
    write_json(folder / 'development_replay.json', counts)
    return counts


def messages(question, evidence):
    return [{'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': json.dumps({'question': question, 'evidence': evidence}, ensure_ascii=False)}]


def score(case, result):
    text = f" {norm(result.get('answer', ''))} "
    content = result['state'] == 'completed' and all(
        any(f' {norm(phrase)} ' in text for phrase in alternatives) for alternatives in case['required'])
    original_ids = {row['id']: row['data']['chunk_id'] for row in result['evidence'] if row['kind'] == 'original_chunk'}
    cited = {original_ids[c] for c in result.get('citations', []) if c in original_ids}
    gold = set(case['gold_chunks'])
    return {'answer_match': content, 'gold_in_context': bool(gold & set(original_ids.values())),
            'original_citation': bool(cited), 'gold_cited': bool(gold & cited),
            'grounded_answer': content and bool(gold & cited), 'original_blocks': len(original_ids),
            'graph_retained': any(row['kind'] != 'original_chunk' for row in result['evidence'])}


async def generate(client, question, evidence):
    schema = copy.deepcopy(ANSWER_SCHEMA)
    ids = sorted({row['id'] for row in evidence})
    if ids:
        schema['properties']['citations']['items'] = {'type': 'string', 'enum': ids}
    else:
        schema['properties']['citations']['maxItems'] = 0
    raw = await asyncio.to_thread(client.chat, messages(question, evidence), schema=schema, max_tokens=128)
    parsed = json.loads(raw)
    if not parsed['answer'].strip() or set(parsed['citations']) - set(ids):
        raise ValueError('Invalid answer or citation')
    return {'state': 'completed', 'evidence': evidence, **parsed}


async def run(folder, cases):
    require_model(8777, 'qwen3-4b-q4km')
    require_model(8779, 'bge-m3-fp16-local')
    client = LocalModelSession(folder / 'inference', caps=CAPS)
    development_replay(folder)
    for domain in DOMAINS:
        workspace = folder / domain
        if not (workspace / 'graph').exists():
            shutil.copytree(PARENT / domain / 'graph', workspace / 'graph')
        rag = make_rag(workspace / 'graph', domain, client)
        await rag.initialize_storages()
        try:
            for case in (row for row in cases if row['domain'] == domain):
                task = workspace / case['id']
                raw = {}
                for mode in ('naive', 'hybrid'):
                    path = task / f'retrieval_{mode}.json'
                    if not path.exists():
                        write_json(path, await retrieve(rag, case['question'], mode))
                    raw[mode] = read(path)
                for method in sorted(METHODS, key=lambda m: content_hash([case['id'], m])):
                    path = task / f'{method}.json'
                    if path.exists():
                        continue
                    trace = raw['naive' if method == 'naive' else 'hybrid']
                    evidence = evidence_for(trace, method)
                    if trace.get('status') == 'success':
                        result = await generate(client, case['question'], evidence)
                    else:
                        result = {'state': 'retrieval_failed', 'evidence': evidence}
                    write_json(path, result)
                print(f'{domain}: {case["id"]} complete', flush=True)
        finally:
            await rag.finalize_storages()
    result = {'id': folder.name, 'cases': len(cases), **summarize(folder, cases), 'usage': client.stats(),
              'completed_at': now()}
    write_json(folder / 'results.json', result)
    write_json(REPORT / 'results.json', result)
    return result


def summarize(folder, cases):
    totals = {method: Counter() for method in METHODS}
    pairs = Counter()
    rows = {}
    for case in cases:
        task = folder / case['domain'] / case['id']
        scores = {}
        for method in METHODS:
            record = read(task / f'{method}.json')
            raw = read(task / f"retrieval_{'naive' if method == 'naive' else 'hybrid'}.json")
            if record['evidence'] != evidence_for(raw, method):
                raise ValueError('Evidence differs from its configured context policy')
            scores[method] = score(case, record)
            totals[method].update(scores[method])
        old, new = (scores[m]['grounded_answer'] for m in ('hybrid', 'original_first'))
        pairs['same' if old == new else 'gains' if new else 'losses'] += 1
        rows[case['id']] = scores
    return {'totals': totals, 'paired_grounded_answer': pairs, 'per_case': rows}


def verify(folder, cases):
    result = read(folder / 'results.json')
    if any(value != result[key] for key, value in summarize(folder, cases).items()):
        raise ValueError('Result recomputation differs')
    with closing(sqlite3.connect((folder / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        rows = db.execute("SELECT id,kind,receipt_sha256 FROM requests WHERE state='success'").fetchall()
    responses = {}
    for key, kind, digest in rows:
        path = folder / 'inference/requests' / f'{key}.json'
        if sha256(path) != digest:
            raise ValueError('Model response receipt differs')
        if kind == 'llm':
            raw = read(path)
            if raw['request_json']['messages'][0]['content'] == SYSTEM:
                responses[content_hash(raw['request_json']['messages'])] = json.loads(
                    raw['response_json']['choices'][0]['message']['content'])
    verified = 0
    for case in cases:
        for method in METHODS:
            record = read(folder / case['domain'] / case['id'] / f'{method}.json')
            if record['state'] != 'completed':
                continue
            payload = messages(case['question'], record['evidence'])
            if responses[content_hash(payload)] != {key: record[key] for key in ('answer', 'citations')}:
                raise ValueError('Answer differs from the actual local model response')
            verified += 1
    result = {'id': folder.name, 'response_hashes_checked': len(rows), 'answers_matched_to_requests': verified,
              'scores_recomputed': True, 'paid_api_requests': 0, 'verified_at': now()}
    write_json(folder / 'verification.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run', 'verify'))
    args = parser.parse_args()
    folder, cases = freeze()
    with run_lock(folder):
        if args.phase == 'run':
            result = asyncio.run(run(folder, cases))
            result = {k: v for k, v in result.items() if k != 'per_case'}
        elif args.phase == 'verify':
            result = verify(folder, cases)
        else:
            result = {'id': folder.name, 'development_replay': development_replay(folder)}
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
