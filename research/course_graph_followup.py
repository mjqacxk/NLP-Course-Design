"""Compare official hybrid LightRAG and strong text controls on the same 40 pages."""

import argparse
import asyncio
import json
import shutil
from collections import Counter

from backend.course_demo import CourseDemo, folder
from backend.course_text_index import read_json
from research.course_facet_retrieval import FIRST_RELEASE
from research.course_round_study import Sparse
from research.expand_course_benchmark import load, page_key
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.verify_course_rounds import audit_ledger


METHODS = ('bm25', 'bge', 'lightrag')
CAPS = {'requests': 180, 'input_tokens': 1_474_560, 'output_tokens': 120_000}


class IsolatedDemo(CourseDemo):
    def __init__(self, root, sparse):
        super().__init__(root, enabled=True)
        self.sparse = sparse

    def lexical(self, target, question):
        return [row['chunk_id'] for row in self.sparse.search(question)]


def prepare():
    root, old, _ = load()
    source = root / 'releases' / FIRST_RELEASE / 'graph40-evaluation.json'
    questions = read_json(source)
    native = folder()
    corpus = read_json(native / 'sources.json')
    pages = {page_key(row) for row in corpus}
    if native.name != old['graph_index'] or len(pages) != 40:
        raise ValueError('Different graph scope')
    if not all({page_key(s) for s in row['sources'].values()} <= pages for row in questions):
        raise ValueError('Question source falls outside graph coverage')
    files = sorted([native / 'sources.json', native / 'ready.json', *(
        p for p in (native / 'graph').rglob('*') if p.is_file() and 'llm_response_cache' not in p.name)])
    spec = {'question_file': str(source.relative_to(ROOT)), 'question_sha256': sha256(source),
            'code_sha256': sha256(ROOT / 'research/course_graph_followup.py'), 'scope': native.name,
            'files': {f.relative_to(native).as_posix(): sha256(f) for f in files}, 'methods': METHODS, 'caps': CAPS,
            'qa': 'Same source Chunk text, official hybrid graph, same answer prompt, 4 pages, 2800 context tokens, 768 output.',
            'primary': 'All reference physical pages included in packed evidence. Answer citations are an identity diagnostic.',
            'gold': 'Autonomous Silver, prior scope exposure; no graph superiority claim from these 17 cases alone.',
            'model': 'qwen3-4b-q4km', 'embedding': 'bge-m3-fp16-local', 'paid_api_requests': 0}
    study = root / 'graph_followup' / content_hash(spec)[:24]
    target = study / 'data/course_design/indexes' / native.name
    if not (study / 'protocol.json').exists():
        for file in files:
            output = target / file.relative_to(native)
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(file, output)
        write_json(study / 'research/course_design/index_pointer.json',
                   {'id': native.name, 'folder': target.relative_to(study).as_posix()})
        write_json(study / 'protocol.json', {'spec': spec, 'created_at': now()})
    write_json(root / 'graph-followup-pointer.json', {'id': study.name})
    return study, target, spec, questions, corpus


async def run():
    study, target, spec, questions, corpus = prepare()
    demo = IsolatedDemo(study, Sparse(corpus))
    # Use an independent budget and workspace without touching the live graph.
    from backend.course_demo import WORKSPACE, make_rag
    demo.client = LocalModelSession(target / 'query_inference', caps=spec['caps'])
    demo.instance = make_rag(target / 'graph', WORKSPACE, demo.client)
    await demo.instance.initialize_storages()
    outcomes = []
    try:
        for case in questions:
            required = {page_key(row) for row in case['sources'].values()}
            for method in sorted(METHODS, key=lambda m: content_hash([case['id'], m])):
                path = study / 'answers' / f"{case['id']}-{method}.json"
                if not path.exists():
                    try:
                        answer = await demo.query(case['question'], method=method, mode='hybrid')
                    except Exception as error:
                        answer = {'error': f'{type(error).__name__}: {error}'}
                    write_json(path, answer)
                answer = read_json(path)
                found = {page_key(row) for row in answer.get('evidence', [])}
                cited = {page_key(row) for row in answer.get('citations', [])}
                outcomes.append({'id': case['id'], 'method': method, 'all_packed': required <= found,
                                 'all_cited': required <= cited, 'error': answer.get('error')})
            print(case['id'], flush=True)
    finally:
        await demo.close()
    summary = {method: dict(Counter('failure' if row['error'] else 'all_evidence' if row['all_packed'] else 'missing_evidence'
                                   for row in outcomes if row['method'] == method)) for method in METHODS}
    ledger = audit_ledger(target / 'query_inference/ledger.sqlite')
    native = folder()
    if any(sha256(native / name) != digest for name, digest in spec['files'].items()):
        raise ValueError('Source graph changed')
    result = {'id': study.name, 'questions': len(questions), 'answers': len(outcomes), 'summary': summary,
              'all_cited': {m: sum(r['method'] == m and r['all_cited'] for r in outcomes) for m in METHODS},
              'usage': ledger['usage'], 'paid_api_requests': 0, 'at': now()}
    write_json(study / 'results.json', result)
    write_json(study / 'outcomes.json', outcomes)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'run'))
    args = parser.parse_args()
    print(prepare()[0] if args.phase == 'prepare' else json.dumps(asyncio.run(run()), ensure_ascii=False))
