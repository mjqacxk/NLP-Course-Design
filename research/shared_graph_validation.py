"""One frozen validation candidate on a real, cross-question shared graph."""

import argparse
import asyncio
import copy
import json
import time
from pathlib import Path

import httpx
import networkx as nx

from research.chronology_study import STRONG_SYSTEM
from research.evidence_selector import bm25
from research.graph_evidence_selection import select
from research.hotpot_qa_core import official_metrics
from research.local_qa_study import parse, score_answer
from research.local_reproduction_client import ANSWER_SCHEMA
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.reproduction_preflight import SharedGraph
from research.reproduction_preflight_audit import pack_sentences
from research.shared_graph_development import METHODS
from research.text_runners import DenseTextIndex
from research.validation_normalization import canonical_text, import_prefix

CODE = ('research/shared_graph_validation.py', 'research/validation_normalization.py', 'research/graph_evidence_selection.py',
        'research/shared_graph_development.py', 'research/reproduction_preflight.py',
        'research/reproduction_preflight_audit.py', 'research/local_reproduction_client.py',
        'research/local_reproduction_client_v2.py', 'research/reproduction_io.py', 'research/text_runners.py',
        'research/chronology_study.py', 'research/local_qa_study.py', 'research/hotpot_qa_core.py')


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def prepare():
    from lightrag.utils_pipeline import make_custom_chunk_id
    cohort = read(ROOT / 'research/completion/validation_cohort.json')
    source = ROOT / cohort['folder']
    if any(sha256(source / name) != expected for name, expected in cohort['files'].items()):
        raise ValueError('Frozen validation data changed')
    documents = []
    sources = {}
    for index, doc in enumerate(read(source / 'documents.json')):
        raw_text = doc['title'] + '\n' + doc['text']
        text = canonical_text(raw_text)
        document = {'document_id': 'validation-' + doc['id'], 'origin_id': doc['title'],
                    'title': doc['title'], 'text': text, 'text_sha256': content_hash(text), 'original_text_sha256': content_hash(raw_text)}
        documents.append(document)
        sources[make_custom_chunk_id(document['document_id'], text)] = {**document, 'sentences': doc['sentences'], 'source_index': index}
    caps = {'requests': len(documents) * 30 + 5000, 'input_tokens': 60_000_000, 'output_tokens': 14_000_000}
    spec = {'scope': 'development validation; not final independent confirmation', 'cohort_id': cohort['id'],
            'text_normalization': 'Official sanitizer to fixed point; original publisher sentences, source titles and references retained unchanged',
            'normalization_parent_descriptor_sha256': sha256(ROOT / 'research/completion/validation_normalization_parent.json'),
            'cohort_manifest_sha256': sha256(source / 'dataset.json'), 'documents_sha256': content_hash(documents),
            'sources_sha256': content_hash(sources), 'methods': list(METHODS), 'caps': caps,
            'code_sha256': {name: sha256(ROOT / name) for name in CODE},
            'reader': {'system': STRONG_SYSTEM, 'schema': ANSWER_SCHEMA, 'max_output_tokens': 256,
                       'source_limit': 4, 'context_tokens': 4000, 'temperature': 0, 'seed': 20261106},
            'official_retrieval': {'mode': 'hybrid', 'top_k': 10, 'chunk_top_k': 8,
                                   'max_entity_tokens': 800, 'max_relation_tokens': 800, 'max_total_tokens': 4000},
            'model': read(ROOT / 'data/local_runtime/runtime_spec.json')['model'],
            'embedding': read(ROOT / 'research/completion/local_embedding_spec.json'),
            'index': 'official1.5.7, one complete original passage per chunk, all candidate passages shared across200 questions, one glean',
            'label_access': 'selection and model receive question, shared graph and original sources only; references used only after response',
            'method_order': 'deterministic hash per question and method', 'candidate_extra_generation_requests': 0,
            'final_test_accessed': False, 'paid_api_requests_cap': 0}
    ident = content_hash(spec)[:24]
    folder = ROOT / 'data/reproduction_local/validation' / ident
    if (folder / 'protocol.json').exists():
        if read(folder / 'protocol.json')['spec'] != spec:
            raise ValueError('Validation algorithm or configuration changed')
    else:
        write_json(folder / 'protocol.json', {'id': ident, 'spec': spec, 'frozen_at': now()})
        for name in CODE:
            path = folder / 'source_original' / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((ROOT / name).read_bytes())
        for name in ('questions.json', 'references.json'):
            (folder / name).write_bytes((source / name).read_bytes())
        write_json(folder / 'documents.json', documents)
        write_json(folder / 'sources.json', sources)
    import_prefix(ROOT, folder, documents, sources)
    write_json(ROOT / 'research/completion/validation_study_pointer.json', {'id': ident, 'folder': folder.relative_to(ROOT).as_posix()})
    return folder, spec, documents, sources


def summarize(folder, spec, documents, client, state):
    rows = [read(path) for path in (folder / 'results').glob('*.json')]
    report = {'id': folder.name, 'state': state, 'documents_planned': len(documents),
              'dense_documents': len(list((folder / 'dense_done').glob('*.json'))),
              'graph_documents': len(list((folder / 'graph_done').glob('*.json'))),
              'graph_complete': (folder / 'graph_quality.json').exists(),
              'answer_tasks_planned': 200 * len(METHODS), 'outcomes': len(rows),
              'complete': len(rows) == 200 * len(METHODS), 'development_validation': True,
              'independent_effect_confirmed': False, 'paid_api_requests': 0, 'usage': client.stats(), 'checked_at': now()}
    report['methods'] = {method: {'n': len(items := [r for r in rows if r['method'] == method]),
                                  'failures': sum(bool(r.get('error')) for r in items),
                                  **{key: sum(r[key] for r in items) / len(items) if items else None for key in ('answer_em', 'answer_f1', 'support_f1', 'joint_f1')}}
                         for method in METHODS}
    write_json(folder / 'summary.json', report)
    write_json(ROOT / 'research/completion/validation_study_status.json', report)
    return report


async def run(phase, limit=0):
    from lightrag import QueryParam
    from research.stage5_experiments import run_lock
    folder, spec, documents, sources = prepare()
    client = LocalModelSession(folder / 'inference', caps=spec['caps'])
    dense = DenseTextIndex(folder / 'dense', corpus_version=content_hash(documents), embed=client.embed,
                           embedding_model='bge-m3-fp16-local', dimension=1024, chunk_tokens=1200, overlap_tokens=100, batch_size=4)
    shared = SharedGraph(folder, client, documents)
    count = 0
    with run_lock(folder):
        summarize(folder, spec, documents, client, 'running_' + phase)
        if phase in ('graph', 'dense'):
            rag = await shared.get() if phase == 'graph' else None
            try:
                for document in documents:
                    stamp = folder / (phase + '_done') / (document['document_id'] + '.json')
                    if stamp.exists():
                        continue
                    began = time.perf_counter()
                    if rag:
                        await rag.ainsert_custom_chunks(document['text'], [document['text']], doc_id=document['document_id'])
                    else:
                        chunks = dense.chunks(document['document_id'], document['text'])
                        if len(chunks) != 1 or chunks[0]['text'] != document['text']:
                            raise ValueError('Validation requires the same complete passage chunk for graph and text baselines')
                        await dense.index_document(document['document_id'], document['text'])
                    write_json(stamp, {'document_id': document['document_id'], 'text_sha256': document['text_sha256'],
                                       'elapsed_s': time.perf_counter() - began, 'completed_at': now()})
                    count += 1
                    report = summarize(folder, spec, documents, client, 'running_' + phase)
                    print(json.dumps({'phase': phase, 'graph_documents': report['graph_documents'], 'dense_documents': report['dense_documents'], 'total': len(documents)}), flush=True)
                    if limit and count >= limit:
                        break
            finally:
                await shared.close()
            if phase == 'graph' and len(list((folder / 'graph_done').glob('*.json'))) == len(documents):
                graph_path = folder / 'graph/shared200/graph_chunk_entity_relation.graphml'
                graph = nx.read_graphml(graph_path)
                chunks = read(folder / 'graph/shared200/kv_store_text_chunks.json')
                if set(chunks) != set(sources) or any(chunks[key]['content'] != row['text'] for key, row in sources.items()):
                    raise ValueError('Frozen original validation passage set differs')
                for _, data in list(graph.nodes(data=True)) + [(f'{a}->{b}', data) for a, b, data in graph.edges(data=True)]:
                    if any(key not in sources for key in data.get('source_id', '').split('<SEP>')):
                        raise ValueError('Unknown validation graph provenance')
                write_json(folder / 'graph_quality.json', {'entities': len(graph), 'relations': graph.number_of_edges(),
                           'isolated': len(list(nx.isolates(graph))), 'graph_sha256': sha256(graph_path),
                           'source_chunks_verified': len(chunks), 'unknown_sources': 0, 'checked_at': now()})
        else:
            if not (folder / 'graph_quality.json').exists() or len(list((folder / 'dense_done').glob('*.json'))) != len(documents):
                raise ValueError('All shared validation passages must be indexed and audited before answering')
            if sha256(folder / 'graph/shared200/graph_chunk_entity_relation.graphml') != read(folder / 'graph_quality.json')['graph_sha256']:
                raise ValueError('Frozen validation graph changed')
            rag = await shared.get()
            graph = nx.read_graphml(folder / 'graph/shared200/graph_chunk_entity_relation.graphml')
            by_document = {row['document_id']: key for key, row in sources.items()}
            meta = read(ROOT / 'research/hotpot_model_pilot/evaluator-source.json')
            evaluator = official_metrics(ROOT / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py', meta['sha256'])
            references = read(folder / 'references.json')
            try:
                for question in read(folder / 'questions.json'):
                    retrieval_file = folder / 'retrieval' / (question['id'] + '.json')
                    if retrieval_file.exists():
                        raw = read(retrieval_file)
                    else:
                        try:
                            raw = await rag.aquery_data(question['question'], QueryParam(enable_rerank=False, **spec['official_retrieval']))
                        except (ValueError, RuntimeError, httpx.HTTPError) as exc:
                            raw = {'status': 'failed', 'error': type(exc).__name__ + ': ' + str(exc), 'data': {}}
                        write_json(retrieval_file, raw)
                    baseline = [row['chunk_id'] for row in raw.get('data', {}).get('chunks', [])]
                    for method in sorted(METHODS, key=lambda m: content_hash(['validation-method-order', question['id'], m])):
                        path = folder / 'results' / (question['id'] + '-' + method + '.json')
                        if path.exists():
                            continue
                        row = {'question_id': question['id'], 'method': method, 'parsed': None, 'evidence': [],
                               'question_type': question['type'], 'retrieval_sha256': sha256(retrieval_file)}
                        began = time.perf_counter()
                        try:
                            if method in ('bge', 'hyde'):
                                retrieval = await dense.retrieve(question['question'], 'naive' if method == 'bge' else 'hyde', generate=client.llm)
                                ranking = [by_document[item['document_id']] for item in retrieval['citations']]
                                trace, data = retrieval['query_trace'], {}
                            elif method == 'bm25':
                                ranking, _ = bm25(question['question'], [{'id': key, 'title': value['title'], 'text': value['text']} for key, value in sources.items()], title_weight=2)
                                trace, data = {'generation_requests': 0}, {}
                            else:
                                if raw.get('status') != 'success':
                                    raise ValueError('Official graph retrieval failed')
                                ranking, trace = select(question['question'], sources, graph, baseline, method=method, limit=4)
                                data = raw.get('data', {})
                            payload = pack_sentences(question['question'], sources, ranking, data)
                            schema = copy.deepcopy(ANSWER_SCHEMA)
                            if payload['evidence']:
                                schema['properties']['citations']['items'] = {'type': 'string', 'enum': [item['id'] for item in payload['evidence']]}
                            else:
                                schema['properties']['citations']['maxItems'] = 0
                            output = await asyncio.to_thread(client.chat, [{'role': 'system', 'content': STRONG_SYSTEM},
                                                       {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}], schema=schema, max_tokens=256)
                            row.update(raw_answer=output, parsed=parse(output, payload['evidence']), evidence=payload['evidence'],
                                       graph=payload['graph'], selection=trace, selected_chunks=ranking[:4])
                        except (ValueError, RuntimeError, httpx.HTTPError) as exc:
                            row['error'] = type(exc).__name__ + ': ' + str(exc)
                        row.update(score_answer(row['parsed'], row['evidence'], references[question['id']], evaluator),
                                   elapsed_s=time.perf_counter() - began, recorded_at=now())
                        write_json(path, row)
                        count += 1
                        if limit and count >= limit:
                            return summarize(folder, spec, documents, client, 'bounded_answers')
                    summarize(folder, spec, documents, client, 'running_answers')
                    print(json.dumps({'validation_question': question['id'], 'outcomes': len(list((folder / 'results').glob('*.json')))}), flush=True)
            finally:
                await shared.close()
        return summarize(folder, spec, documents, client, 'phase_complete_' + phase)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'dense', 'graph', 'answers'))
    parser.add_argument('--limit', type=int, default=0, help='New documents or answer tasks in this invocation;0 means full phase')
    args = parser.parse_args()
    if args.limit < 0:
        parser.error('Nonnegative limit required')
    if args.phase == 'prepare':
        folder, spec, _, _ = prepare()
        result = {'id': folder.name, 'methods': spec['methods'], 'prepared': True}
    else:
        result = asyncio.run(run(args.phase, args.limit))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
