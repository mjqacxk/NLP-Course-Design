"""Post-hoc, local-only packing ablations on the preserved eighty-question cohort."""

import argparse
import asyncio
import json
from collections import Counter

import tiktoken

from research.course_effect_audit import cluster_interval
from research.four_domain_evidence_priority import generate, messages, score
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_local_study import pack_evidence
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock
from research.verify_course_rounds import audit_ledger

PARENT = ROOT / 'data/reproduction_local/course_effect_studies/7671c9fa9b1af82857fe65e8'
REPORT = ROOT / 'research/bc_round'
METHODS = ('original_only', 'reserved_2000')
CAPS = {'requests': 170, 'input_tokens': 1_392_640, 'output_tokens': 21_760}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def tokens(evidence):
    return len(tiktoken.get_encoding('cl100k_base').encode(json.dumps(evidence), disallowed_special=()))


def pack(raw, method):
    data = raw.get('data', {})
    originals = {'data': {'chunks': data.get('chunks', [])}}
    if method == 'original_only':
        return pack_evidence(originals, cap=3000)
    if method != 'reserved_2000':
        raise ValueError('Unknown ablation')
    result = pack_evidence(originals, cap=2000)
    graph = pack_evidence({'data': {k: data.get(k, []) for k in ('entities', 'relationships')}}, cap=3000)
    for row in graph:
        if tokens(result + [row]) <= 3000:
            result.append(row)
    return result


def prepare():
    cases = read(PARENT / 'cases.json')['items']
    files = [PARENT / 'cases.json', PARENT / 'protocol.json']
    for case in cases:
        folder = PARENT / case['domain'] / 'answers' / case['id']
        files += [folder / name for name in ('hybrid_retrieval.json', 'naive.json', 'hybrid.json', 'original_first.json')]
    spec = {'parent': PARENT.relative_to(ROOT).as_posix(),
            'interpretation': 'Post-hoc diagnostic on exposed eighty questions; not an independent confirmation.',
            'cases': [row['id'] for row in cases], 'methods': METHODS, 'caps': CAPS,
            'frozen_files': {p.relative_to(ROOT).as_posix(): sha256(p) for p in files},
            'code_sha256': sha256(ROOT / 'research/bc_packing_ablation.py'),
            'budget_tokens': 3000, 'max_output': 128, 'reserved_original_tokens': 2000,
            'control': 'Identical archived Hybrid candidates and existing factual reader; whole records only.',
            'metrics': ['reference_phrase', 'original_citation_conjunction', 'context_tokens', 'graph_tokens'],
            'statistics': 'Paired document-cluster bootstrap within four domains; exploratory 95% intervals.',
            'human_gold': False, 'paid_api_requests': 0}
    folder = REPORT / 'packing' / content_hash(spec)[:24]
    if not (folder / 'protocol.json').exists():
        write_json(folder / 'protocol.json', {'spec': spec, 'frozen_at': now()})
    write_json(REPORT / 'packing-pointer.json', {'folder': folder.relative_to(ROOT).as_posix()})
    return folder, spec, cases


def summarize(folder, spec, cases):
    methods = ('naive', 'hybrid', 'original_first', *METHODS)
    rows = []
    for case in cases:
        for method in methods:
            path = (PARENT / case['domain'] / 'answers' / case['id'] / (method + '.json')
                    if method not in METHODS else folder / 'answers' / case['id'] / (method + '.json'))
            if not path.exists():
                continue
            answer = read(path)
            evidence = answer.get('evidence', [])
            rows.append({'id': case['id'], 'document': case['document_id'], 'domain': case['domain'],
                         'method': method, **score(case, answer), 'error': answer.get('error'),
                         'context_tokens': tokens(evidence),
                         'graph_tokens': tokens([r for r in evidence if r['kind'] != 'original_chunk'])})
    totals = {m: {key: sum(r[key] for r in rows if r['method'] == m)
                  for key in ('answer_match', 'grounded_answer', 'gold_in_context', 'graph_retained')}
              for m in methods}
    counts = Counter(r['method'] for r in rows)
    comparisons = {}
    scores = {(r['id'], r['method']): r for r in rows}
    if all(counts[m] == len(cases) for m in methods):
        for new, old in [('original_only', 'original_first'), ('reserved_2000', 'original_first'),
                         ('original_only', 'naive'), ('reserved_2000', 'hybrid')]:
            diffs = [(c['domain'], c['document_id'], int(scores[c['id'], new]['grounded_answer'])
                      - int(scores[c['id'], old]['grounded_answer'])) for c in cases]
            comparisons[new + '_minus_' + old] = {
                'delta': sum(d[2] for d in diffs) / len(diffs), 'ci95': cluster_interval(diffs),
                'win_tie_loss': dict(Counter('win' if d[2] > 0 else 'loss' if d[2] < 0 else 'tie' for d in diffs))}
    result = {'questions': len(cases), 'completed': dict(counts), 'totals': totals,
              'comparisons': comparisons, 'interpretation': spec['interpretation'], 'at': now()}
    write_json(folder / 'outcomes.json', rows)
    write_json(folder / 'results.json', result)
    return result


async def run():
    folder, spec, cases = prepare()
    with run_lock(folder):
        client = LocalModelSession(folder / 'inference', caps=CAPS)
        for case in cases:
            raw = read(PARENT / case['domain'] / 'answers' / case['id'] / 'hybrid_retrieval.json')
            for method in sorted(METHODS, key=lambda m: content_hash([case['id'], m])):
                path = folder / 'answers' / case['id'] / (method + '.json')
                if path.exists():
                    continue
                evidence = pack(raw, method)
                try:
                    result = await generate(client, case['question'], evidence)
                except Exception as error:
                    result = {'state': 'failed', 'evidence': evidence, 'answer': '', 'citations': [],
                              'error': type(error).__name__ + ': ' + str(error)}
                write_json(path, result)
            result = summarize(folder, spec, cases)
            print(case['id'], result['completed'], flush=True)
        return verify(folder, spec, cases)


def verify(folder, spec, cases):
    for name, digest in spec['frozen_files'].items():
        assert sha256(ROOT / name) == digest, name
    ledger = audit_ledger(folder / 'inference/ledger.sqlite')
    receipts = {}
    for path in (folder / 'inference/requests').glob('*.json'):
        record = read(path)
        if 'error' not in record:
            receipts[content_hash(record['request_json']['messages'])] = record
    for case in cases:
        raw = read(PARENT / case['domain'] / 'answers' / case['id'] / 'hybrid_retrieval.json')
        for method in METHODS:
            result = read(folder / 'answers' / case['id'] / (method + '.json'))
            evidence = pack(raw, method)
            assert result['evidence'] == evidence and tokens(evidence) <= 3000
            if result['state'] == 'completed':
                rec = receipts[content_hash(messages(case['question'], evidence))]
                parsed = json.loads(rec['response_json']['choices'][0]['message']['content'])
                assert parsed['answer'] == result['answer'] and parsed['citations'] == result['citations']
                assert rec['endpoint'] == 'http://127.0.0.1:8777/v1/chat/completions'
    result = summarize(folder, spec, cases)
    result.update(ledger=ledger, frozen_files_verified=len(spec['frozen_files']), verified_at=now())
    write_json(folder / 'verification.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run', 'verify'))
    args = parser.parse_args()
    if args.phase == 'run':
        print(json.dumps(asyncio.run(run()), ensure_ascii=False))
    else:
        folder, spec, cases = prepare()
        print(folder if args.phase == 'prepare' else json.dumps(verify(folder, spec, cases), ensure_ascii=False))
