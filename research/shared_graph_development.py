"""Controlled development comparison on the actual shared200 official graph."""

import argparse
import asyncio
import copy
import json
import shutil
from pathlib import Path

import networkx as nx
import httpx

from backend.config import ROOT
from research.chronology_study import STRONG_SYSTEM
from research.evidence_selector import bm25
from research.graph_evidence_selection import select
from research.hotpot_qa_core import official_metrics
from research.local_qa_study import parse, score_answer
from research.local_reproduction_client import ANSWER_SCHEMA
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json
from research.reproduction_preflight import SharedGraph
from research.reproduction_preflight_audit import original_sources, pack_sentences
from research.text_runners import DenseTextIndex

METHODS = ('official', 'simple_title', 'candidate', 'without_disambiguation', 'without_bridge',
           'without_provenance', 'bm25', 'bge', 'hyde')
CAPS = {'requests': 1500, 'input_tokens': 8_000_000, 'output_tokens': 1_000_000}


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def prepare():
    pointer = read(ROOT / 'research/completion/preflight_pointer.json')
    parent = ROOT / pointer['folder']
    audit = read(parent / 'audit_context800/summary.json')
    if not audit['complete'] or audit['original_chunks_verified'] != 200:
        raise ValueError('Complete and verify the actual shared200 preflight first')
    sources = original_sources(parent)
    origin_ids = {row['origin_id'] for row in sources.values()}
    all_questions = read(ROOT / 'data/large_local_studies/6467fa8d4c61772668098782/questions.json')
    questions = [q for q in all_questions if {doc['id'] for doc in q['documents']} <= origin_ids][:20]
    if not questions:
        raise ValueError('No already-exposed questions fully covered by development source pool')
    graph_files = {str(path.relative_to(parent)): sha256(path) for path in (parent / 'graph').rglob('*') if path.is_file()}
    spec = {'scope': 'Already-exposed development questions only; no independent or paper-effect claim',
            'parent_protocol_sha256': sha256(parent / 'protocol.json'), 'sources_sha256': content_hash(sources),
            'questions_sha256': content_hash(questions), 'graph_files': graph_files,
            'reader': 'same frozen strong reader for all methods', 'methods': list(METHODS), 'caps': CAPS,
            'official_context_budget': {'max_entity_tokens': 800, 'max_relation_tokens': 800, 'max_total_tokens': 4000},
            'max_sources': 4, 'context_tokens': 4000, 'answer_output_tokens': 256,
            'code_sha256': {name: sha256(ROOT / name) for name in ('research/shared_graph_development.py',
                'research/graph_evidence_selection.py', 'research/reproduction_preflight_audit.py',
                'research/local_reproduction_client.py', 'research/local_reproduction_client_v2.py', 'research/reproduction_io.py')}}
    ident = content_hash(spec)[:24]
    folder = ROOT / 'data/reproduction_local/development' / ident
    if (folder / 'protocol.json').exists() and read(folder / 'protocol.json')['spec'] != spec:
        raise ValueError('Development protocol differs')
    if not (folder / 'protocol.json').exists():
        write_json(folder / 'protocol.json', {'id': ident, 'spec': spec, 'frozen_at': now()})
        for name in ('graph', 'dense'):
            shutil.copytree(parent / name, folder / name)
        write_json(folder / 'documents.json', read(parent / 'documents.json'))
        write_json(folder / 'questions.json', questions)
        write_json(folder / 'sources.json', sources)
    write_json(ROOT / 'research/completion/development_selector_pointer.json', {'id': ident, 'folder': folder.relative_to(ROOT).as_posix()})
    return folder, questions, sources


async def execute():
    folder, questions, sources = prepare()
    client = LocalModelSession(folder / 'inference', caps=CAPS)
    documents = read(folder / 'documents.json')
    shared = SharedGraph(folder, client, documents)
    from lightrag import QueryParam
    rag = await shared.get()
    dense = DenseTextIndex(folder / 'dense', corpus_version=content_hash(documents), embed=client.embed,
                           embedding_model='bge-m3-fp16-local', dimension=1024, chunk_tokens=1200, overlap_tokens=100)
    graph = nx.read_graphml(folder / 'graph/shared200/graph_chunk_entity_relation.graphml')
    chunk_for_document = {row['document_id']: key for key, row in sources.items()}
    meta = read(ROOT / 'research/hotpot_model_pilot/evaluator-source.json')
    evaluator = official_metrics(ROOT / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py', meta['sha256'])
    references = read(ROOT / 'data/large_local_studies/6467fa8d4c61772668098782/references.json')
    try:
        for index, question in enumerate(questions):
            retrieval_file = folder / 'retrieval' / (question['id'] + '.json')
            if retrieval_file.exists():
                raw = read(retrieval_file)
            else:
                try:
                    raw = await rag.aquery_data(question['question'], QueryParam(mode='hybrid', top_k=10, chunk_top_k=8,
                        max_entity_tokens=800, max_relation_tokens=800, max_total_tokens=4000, enable_rerank=False))
                except (ValueError, RuntimeError, httpx.HTTPError) as exc:
                    raw = {'status': 'failed', 'error': type(exc).__name__ + ': ' + str(exc), 'data': {}}
                write_json(retrieval_file, raw)
            baseline = [row['chunk_id'] for row in raw.get('data', {}).get('chunks', [])]
            for method in METHODS:
                path = folder / 'results' / (question['id'] + '-' + method + '.json')
                if path.exists():
                    continue
                row = {'question_id': question['id'], 'method': method, 'development_only': True,
                       'parsed': None, 'evidence': [], 'retrieval_sha256': sha256(retrieval_file)}
                try:
                    if method in ('bge', 'hyde'):
                        retrieval = await dense.retrieve(question['question'], 'naive' if method == 'bge' else 'hyde', generate=client.llm)
                        ranking = [chunk_for_document[item['document_id']] for item in retrieval['citations']]
                        trace, data = retrieval['query_trace'], {}
                    elif method == 'bm25':
                        ranking, _ = bm25(question['question'], [{'id': key, 'title': value['title'], 'text': value['text']} for key, value in sources.items()], title_weight=2)
                        trace, data = {'generation_requests': 0}, {}
                    else:
                        if raw.get('status') != 'success':
                            raise ValueError('Official hybrid retrieval failed')
                        ranking, trace = select(question['question'], sources, graph, baseline, method=method, limit=4)
                        data = raw.get('data', {})
                    payload = pack_sentences(question['question'], sources, ranking, data)
                    schema = copy.deepcopy(ANSWER_SCHEMA)
                    if payload['evidence']:
                        schema['properties']['citations']['items'] = {'type': 'string', 'enum': [item['id'] for item in payload['evidence']]}
                    else:
                        schema['properties']['citations']['maxItems'] = 0
                    output = await asyncio.to_thread(client.chat, [{'role': 'system', 'content': STRONG_SYSTEM},
                                                                  {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
                                                    schema=schema, max_tokens=256)
                    row.update(raw_answer=output, evidence=payload['evidence'], graph=payload['graph'], selection=trace,
                               selected_chunks=ranking[:4], parsed=parse(output, payload['evidence']))
                except (ValueError, RuntimeError, httpx.HTTPError) as exc:
                    row['error'] = type(exc).__name__ + ': ' + str(exc)
                row.update(score_answer(row['parsed'], row['evidence'], references[question['id']], evaluator), recorded_at=now())
                write_json(path, row)
            summarize(folder, questions, client)
            print(json.dumps({'development_question': index + 1, 'total': len(questions)}), flush=True)
    finally:
        await shared.close()
    return summarize(folder, questions, client)


def summarize(folder, questions, client):
    rows = [read(path) for path in (folder / 'results').glob('*.json')]
    methods = {}
    for method in METHODS:
        subset = [row for row in rows if row['method'] == method]
        methods[method] = {'n': len(subset), 'failures': sum(bool(row.get('error')) for row in subset),
                           **{metric: sum(row[metric] for row in subset) / len(subset) if subset else None
                              for metric in ('answer_em', 'answer_f1', 'support_f1', 'joint_f1')}}
    result = {'id': folder.name, 'questions': len(questions), 'question_types': {kind: sum(q['type'] == kind for q in questions) for kind in ('comparison', 'bridge')},
              'complete': len(rows) == len(questions) * len(METHODS), 'outcomes': len(rows), 'methods': methods,
              'usage': client.stats(), 'development_only': True, 'independent_effect_confirmed': False,
              'paid_api_requests': 0, 'checked_at': now()}
    write_json(folder / 'summary.json', result)
    write_json(ROOT / 'research/completion/development_selector_status.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(asyncio.run(execute()), ensure_ascii=False))


if __name__ == '__main__':
    main()
