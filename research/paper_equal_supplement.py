"""Replace an equal-length evidence supplement on exposed LightRAG cases."""

import asyncio
import json
from collections import Counter

import httpx

from research.bc_packing_ablation import PARENT, read
from research.four_domain_evidence_priority import generate, score
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock
from research.verify_course_rounds import audit_ledger

SUPPLEMENT = 192
CAPS = {'requests': 36, 'input_tokens': 294912, 'output_tokens': 4608}
METHODS = ('text_supplement', 'graph_supplement')


def token_ids(http, text):
    return http.post('http://127.0.0.1:8777/tokenize', json={'content': text, 'add_special': False}).raise_for_status().json()['tokens']


def clip(http, text):
    ids = token_ids(http, text)
    if len(ids) < SUPPLEMENT:
        return None
    prefix = http.post('http://127.0.0.1:8777/detokenize', json={'tokens': ids[:SUPPLEMENT]}).raise_for_status().json()['content']
    if not text.startswith(prefix) or len(token_ids(http, prefix)) != SUPPLEMENT:
        return None
    return prefix


def prepare():
    base = ROOT / 'research/paper_equal_supplement'
    # Freeze eligible inputs once before generation. Reuse them on resume.
    pointer = base / 'input-pointer.json'
    if pointer.exists():
        value = read(pointer)
        path = ROOT / value['path']
        if value['code_sha256'] != sha256(__file__) or value['sha256'] != sha256(path):
            raise ValueError('Frozen supplement inputs differ')
        return path.parent, read(path)
    rows = read(PARENT / 'cases.json')['items']
    selected = []
    with httpx.Client(timeout=20, trust_env=False) as http:
        for doc in sorted({c['document_id'] for c in rows}):
            candidates = sorted((c for c in rows if c['document_id'] == doc), key=lambda c: content_hash(['equal-supplement', c['id']]))
            for case in candidates:
                raw_file = PARENT / case['domain'] / 'answers' / case['id'] / 'hybrid_retrieval.json'
                raw = read(raw_file)['data']
                chunks = raw['chunks']
                if len(chunks) < 2:
                    continue
                graph = '\n'.join([f"{r['entity_name']}: {r['description']}" for r in raw['entities']]
                                  + [f"{r['src_id']} → {r['tgt_id']}: {r['description']}" for r in raw['relationships']])
                text_tail, graph_tail = clip(http, chunks[1]['content']), clip(http, graph)
                if text_tail is None or graph_tail is None:
                    continue
                first = {'id': 'C0', 'kind': 'original_chunk', 'data': {'chunk_id': chunks[0]['chunk_id'], 'content': chunks[0]['content']}}
                text = {'id': 'C1', 'kind': 'original_chunk', 'data': {'chunk_id': chunks[1]['chunk_id'], 'content': text_tail}}
                graph_row = {'id': 'G1', 'kind': 'generated_graph_description', 'data': {'content': graph_tail}}
                selected.append({'case': case, 'retrieval_sha256': sha256(raw_file),
                                 'contexts': dict(zip(METHODS, ([first, text], [first, graph_row]), strict=True))})
                break
    spec = {'cases': [r['case']['id'] for r in selected], 'input_sha256': content_hash(selected),
            'code_sha256': sha256(__file__), 'caps': CAPS, 'supplement_qwen_tokens': SUPPLEMENT,
            'scope': 'one eligible case per document from the exposed 80; selection uses retrieved lengths and stable hash',
            'control': 'identical first original chunk, replace exactly 192 Qwen content tokens; wrapper tokens may differ'}
    folder = base / content_hash(spec)[:24]
    write_json(folder / 'protocol.json', {'spec': spec, 'frozen_at': now()})
    path = folder / 'inputs.json'
    write_json(path, selected)
    write_json(pointer, {'path': path.relative_to(ROOT).as_posix(), 'sha256': sha256(path), 'code_sha256': sha256(__file__)})
    return folder, selected


async def run():
    folder, items = prepare()
    with run_lock(folder):
        client = LocalModelSession(folder / 'inference', caps=CAPS)
        scores = []
        for item in items:
            case = item['case']
            for method in sorted(METHODS, key=lambda m: content_hash([case['id'], m])):
                evidence = item['contexts'][method]
                path = folder / 'answers' / f'{case["id"]}-{method}.json'
                if not path.exists():
                    try:
                        result = await generate(client, case['question'], evidence)
                    except (RuntimeError, ValueError) as error:
                        result = {'state': 'error', 'error': str(error), 'answer': '', 'citations': [], 'evidence': evidence}
                    write_json(path, result)
                # Only count a reference if the original text visible to the model contains the anchor.
                anchor = ' '.join(case['anchor'].split())
                visible = [row['data']['chunk_id'] for row in evidence if row['kind'] == 'original_chunk'
                           and anchor in ' '.join(row['data']['content'].split())]
                result = read(path)
                scores.append({'id': case['id'], 'domain': case['domain'], 'method': method,
                               'error': bool(result.get('error')), **score({**case, 'gold_chunks': visible}, result)})
            print(case['id'], flush=True)
        summary = {m: {k: sum(row[k] for row in scores if row['method'] == m) for k in
                       ('answer_match', 'grounded_answer', 'gold_in_context', 'error')} for m in METHODS}
        groups = {(row['id'], row['method']): row['grounded_answer'] for row in scores}
        paired = Counter(int(groups[row['case']['id'], METHODS[1]]) - int(groups[row['case']['id'], METHODS[0]]) for row in items)
        write_json(folder / 'results.json', {'n': len(items), 'domains': dict(Counter(item['case']['domain'] for item in items)),
                   'summary': summary, 'graph_relative_to_text': {'wins': paired[1], 'ties': paired[0], 'losses': paired[-1]},
                   'scores': scores, 'ledger': audit_ledger(folder / 'inference/ledger.sqlite'), 'finished_at': now()})
        write_json(folder.parent / 'active.json', {'folder': folder.relative_to(ROOT).as_posix(),
                   'results_sha256': sha256(folder / 'results.json')})
        print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    asyncio.run(run())
