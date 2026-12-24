"""Frozen independent shared-graph experiments, gated behind validation selection.

The inference runner never loads reference answers. All nine methods share the
same original corpus, reader, passage packer and validated selection code.
"""

import argparse
import asyncio
import copy
import json
import re
import time
from collections import Counter
from pathlib import Path

import httpx
import networkx as nx

from research.chronology_study import STRONG_SYSTEM
from research.confirmation_acquisition import candidate, read
from research.evidence_selector import bm25
from research.graph_evidence_selection import select
from research.local_graph_runtime import OPTIONS, make_rag
from research.local_qa_study import parse
from research.local_reproduction_client import ANSWER_SCHEMA
from research.local_reproduction_client_v2 import LocalModelSession
from research.local_secondary_client import SecondaryReaderClient
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.reproduction_preflight_audit import pack_sentences
from research.text_runners import DenseTextIndex
from research.validation_normalization import canonical_text

CODE = ('research/confirmation_study.py', 'research/confirmation_analysis.py',
        'research/local_graph_runtime.py', 'research/local_secondary_client.py',
        'research/local_reproduction_client.py', 'research/local_reproduction_client_v2.py',
        'research/reproduction_preflight_audit.py', 'research/graph_evidence_selection.py',
        'research/text_runners.py', 'research/chronology_study.py', 'research/local_qa_study.py',
        'research/two_wiki_metrics.py', 'research/shared_graph_analysis.py', 'research/reproduction_io.py')


def secondary_subset(questions, total=200, seed='source-disjoint-confirmation-v1/second-reader'):
    if total % 2:
        raise ValueError('The secondary-reader subset has fixed equal type quotas')
    selected = []
    for kind in ('comparison', 'bridge'):
        rows = sorted((q for q in questions if q['type'] == kind), key=lambda q: content_hash([seed, q['id']]))
        if len(rows) < total // 2:
            raise ValueError('Insufficient primary questions for the fixed secondary subset')
        selected.extend(q['id'] for q in rows[:total // 2])
    return sorted(selected)


def verify_runtime(phase, spec, root=ROOT):
    root = Path(root)
    profiles = []
    if phase == 'secondary':
        model = spec['secondary_model']
        profiles.append((8780, 'phi4-mini-q4km', root / model['file'], model['sha256']))
    else:
        embedding = spec['embedding']
        profiles.append((8779, 'bge-m3-fp16-local', root / 'data/local_runtime/embedding' / embedding['filename'], embedding['sha256']))
        if phase != 'dense':
            model = spec['model']
            profiles.append((8777, 'qwen3-4b-q4km', root / 'data/local_runtime' / model['filename'], model['sha256']))
    records = []
    with httpx.Client(timeout=15, trust_env=False, follow_redirects=False) as health:
        for port, alias, file, expected in profiles:
            response = health.get(f'http://127.0.0.1:{port}/props')
            response.raise_for_status()
            props = response.json()
            if (props.get('model_alias') != alias or Path(props.get('model_path', '')).resolve() != file.resolve()
                    or props.get('default_generation_settings', {}).get('n_ctx') != 8192
                    or props.get('total_slots') != 1 or sha256(file) != expected):
                raise ValueError('The local endpoint is not the pinned independent-experiment model')
            records.append({'port': port, 'alias': alias, 'model_sha256': expected, 'props': props})
    return {'checked_at': now(), 'models': records, 'model_generation_requests': 0}


def prepare(source, root=ROOT):
    from lightrag.utils_pipeline import make_custom_chunk_id

    root = Path(root)
    selected, selected_sha = candidate(root)
    if source not in ('hotpotqa', '2wikimultihopqa'):
        raise ValueError('Unplanned independent benchmark')
    pointer = root / 'research/completion' / ('confirmation_' + source + '_pointer.json')
    if not pointer.exists():
        raise ValueError('Acquire and freeze the independent public cohort before preparing its experiment')
    cohort = root / read(pointer)['folder']
    protocol, manifest = read(cohort / 'protocol.json'), read(cohort / 'dataset.json')
    if (protocol['id'] != manifest['id'] or protocol['spec']['candidate_id'] != selected['id']
            or protocol['spec']['source'] != source or manifest['source'] != source
            or sha256(cohort / 'protocol.json') != manifest['sampling_protocol_sha256']):
        raise ValueError('Independent source or final-candidate identity differs')
    if any(sha256(root / name) != expected for name, expected in protocol['spec']['code_sha256'].items()):
        raise ValueError('Execution source changed since independent sampling was frozen')
    if any(sha256(cohort / name) != expected for name, expected in manifest['files'].items()):
        raise ValueError('Frozen independent data bytes changed')
    questions = read(cohort / 'questions.json')
    if (len({q['id'] for q in questions}) != manifest['n'] or len(questions) != manifest['n']
            or any(not re.fullmatch(r'[A-Za-z0-9_-]+', q['id']) for q in questions)
            or dict(Counter(q['type'] for q in questions)) != protocol['spec']['quotas']):
        raise ValueError('The independent question grid or fixed type quotas differ')
    documents, sources = [], {}
    for index, original in enumerate(read(cohort / 'documents.json')):
        text = canonical_text(original['title'] + '\n' + original['text'])
        doc = {'document_id': source + '-' + original['id'], 'origin_id': original['title'],
               'title': original['title'], 'text': text, 'text_sha256': content_hash(text)}
        documents.append(doc)
        sources[make_custom_chunk_id(doc['document_id'], text)] = {**doc, 'sentences': original['sentences'], 'source_index': index}
    subset = secondary_subset(questions) if source == 'hotpotqa' else []
    n, d = len(questions), len(documents)
    requests = d * 30 + n * 24 + 100
    caps = {'requests': requests, 'input_tokens': requests * 8192, 'output_tokens': d * 12288 + n * (9 * 256 + 2048)}
    spec = {'scope': 'independent confirmation; publisher annotations, not project human Gold',
            'source': source, 'cohort_id': manifest['id'], 'cohort_folder': cohort.relative_to(root).as_posix(),
            'cohort_manifest_sha256': sha256(cohort / 'dataset.json'),
            'candidate_id': selected['id'], 'candidate_protocol_sha256': selected_sha,
            'methods': selected['spec']['core_methods'], 'reader': selected['spec']['reader'],
            'model': selected['spec']['model'], 'embedding': selected['spec']['embedding'],
            'official_retrieval': {'mode': 'hybrid', 'top_k': 10, 'chunk_top_k': 8,
                                  'max_entity_tokens': 800, 'max_relation_tokens': 800, 'max_total_tokens': 4000},
            'graph_options': OPTIONS, 'documents_sha256': content_hash(documents), 'sources_sha256': content_hash(sources),
            'question_sha256': content_hash(questions), 'questions': n, 'caps': caps,
            'secondary_subset_ids': subset, 'secondary_caps': {'requests': len(subset) * 9,
                'input_tokens': len(subset) * 9 * 8192, 'output_tokens': len(subset) * 9 * 256},
            'secondary_model': {key: value for key, value in read(root / 'research/completion/secondary_model_preselection.json').items()
                                if key in ('repository', 'revision', 'file', 'sha256', 'quantization')},
            'second_model_scope': 'Reader robustness on the same fixed per-method retrieved evidence; graph and retrieval remain primary-model products',
            'method_order_seed': 'independent-confirmation-method-order-v1', 'code_sha256': {name: sha256(root / name) for name in CODE},
            'inference_reads_references': False, 'automatic_request_retries': 0, 'paid_api_request_cap': 0}
    if spec['reader'] != {'system': STRONG_SYSTEM, 'schema': ANSWER_SCHEMA, 'max_output_tokens': 256,
                           'source_limit': 4, 'context_tokens': 4000, 'temperature': 0, 'seed': 20261106}:
        raise ValueError('The independent reader differs from the validated fixed reader')
    ident = content_hash(spec)[:24]
    output_pointer = root / 'research/completion' / ('confirmation_' + source + '_study_pointer.json')
    if output_pointer.exists() and read(output_pointer)['id'] != ident:
        raise ValueError('An independent experiment cannot silently reset into another configuration')
    folder = root / 'data/reproduction_local/confirmation_studies' / ident
    if (folder / 'protocol.json').exists():
        if read(folder / 'protocol.json')['spec'] != spec:
            raise ValueError('Frozen independent execution changed')
        for name, value in [('questions.json', questions), ('documents.json', documents), ('sources.json', sources)]:
            if read(folder / name) != value:
                raise ValueError('Frozen independent execution inputs changed')
    else:
        write_json(folder / 'protocol.json', {'id': ident, 'spec': spec, 'frozen_at': now()})
        for name, value in [('questions.json', questions), ('documents.json', documents), ('sources.json', sources)]:
            write_json(folder / name, value)
        for name in CODE:
            target = folder / 'source_original' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((root / name).read_bytes())
    write_json(output_pointer, {'id': ident, 'folder': folder.relative_to(root).as_posix()})
    return folder, spec, documents, sources


def reader_request(payload, secondary=False):
    schema = copy.deepcopy(ANSWER_SCHEMA)
    if payload['evidence']:
        schema['properties']['citations']['items'] = {'type': 'string', 'enum': [row['id'] for row in payload['evidence']]}
    else:
        schema['properties']['citations']['maxItems'] = 0
    messages = [{'role': 'system', 'content': STRONG_SYSTEM}, {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
    body = {'model': 'phi4-mini-q4km' if secondary else 'qwen3-4b-q4km', 'messages': messages,
            'temperature': 0, 'seed': 20261106, 'max_tokens': 256, 'stream': False,
            'response_format': {'type': 'json_schema', 'json_schema': {'name': 'result', 'strict': True, 'schema': schema}}}
    if not secondary:
        body['chat_template_kwargs'] = {'enable_thinking': False}
    endpoint = 'http://127.0.0.1:' + ('8780' if secondary else '8777') + '/v1/chat/completions'
    return messages, schema, endpoint, body


async def answer(client, payload, row, path, *, secondary=False):
    """Persist the real raw response before reporting parse/transport failure."""
    if path.exists():
        old = read(path)
        if old['question_id'] != row['question_id'] or old['method'] != row['method'] or old.get('payload') != payload:
            raise ValueError('Existing independent outcome has different evidence or identity')
        return old
    began, transport_error = time.perf_counter(), None
    result = {**row, 'payload': payload, 'payload_sha256': content_hash(payload), 'parsed': None}
    messages, schema, endpoint, body = reader_request(payload, secondary)
    receipt = client.folder / 'requests' / (content_hash([endpoint, body]) + '.json')
    try:
        result['raw_answer'] = await asyncio.to_thread(client.chat, messages, schema=schema, max_tokens=256)
        result['answer_receipt'] = receipt.name
        result['answer_receipt_sha256'] = sha256(receipt)
        result['parsed'] = parse(result['raw_answer'], payload['evidence'])
    except (ValueError, RuntimeError, httpx.HTTPError) as error:
        result['error'] = type(error).__name__ + ': ' + str(error)
        if receipt.exists():
            result.update(answer_receipt=receipt.name, answer_receipt_sha256=sha256(receipt))
        if not result.get('raw_answer'):
            transport_error = error
    result.update(elapsed_s=time.perf_counter() - began, recorded_at=now())
    write_json(path, result)
    if transport_error:
        raise transport_error
    return result


def audit_graph(folder, sources):
    graph_path = folder / 'graph/confirmation/graph_chunk_entity_relation.graphml'
    graph = nx.read_graphml(graph_path)
    chunks = read(graph_path.parent / 'kv_store_text_chunks.json')
    if set(chunks) != set(sources) or any(chunks[key]['content'] != value['text'] for key, value in sources.items()):
        raise ValueError('Independent graph originals differ from the frozen shared corpus')
    for _, data in list(graph.nodes(data=True)) + [(f'{a}->{b}', data) for a, b, data in graph.edges(data=True)]:
        if any(key not in sources for key in data.get('source_id', '').split('<SEP>')):
            raise ValueError('Unknown independent graph provenance')
    report = {'entities': len(graph), 'relations': graph.number_of_edges(), 'isolated': nx.number_of_isolates(graph),
              'source_chunks_verified': len(chunks), 'unknown_sources': 0, 'graph_sha256': sha256(graph_path), 'checked_at': now()}
    write_json(folder / 'graph_quality.json', report)
    return report


def summarize(folder, spec, client, state, root=ROOT):
    primary = [read(path) for path in (folder / 'primary').glob('*.json')]
    secondary = [read(path) for path in (folder / 'secondary').glob('*.json')]
    result = {'id': folder.name, 'source': spec['source'], 'state': state,
              'dense_documents': len(list((folder / 'dense_done').glob('*.json'))),
              'graph_documents': len(list((folder / 'graph_done').glob('*.json'))),
              'documents_planned': len(read(folder / 'documents.json')), 'graph_audited': (folder / 'graph_quality.json').exists(),
              'primary_outcomes': len(primary), 'primary_planned': spec['questions'] * len(spec['methods']),
              'secondary_outcomes': len(secondary), 'secondary_planned': len(spec['secondary_subset_ids']) * len(spec['methods']),
              'primary_failures': sum(bool(row.get('error')) for row in primary),
              'secondary_failures': sum(bool(row.get('error')) for row in secondary),
              'current_client_usage': client.stats(), 'independent_effect_confirmed': False,
              'paid_api_requests': 0, 'checked_at': now()}
    write_json(folder / 'summary.json', result)
    write_json(Path(root) / 'research/completion' / ('confirmation_' + spec['source'] + '_study_status.json'), result)
    return result


async def run(source, phase, *, limit=8, root=ROOT):
    if phase not in ('dense', 'graph', 'primary', 'secondary') or limit < 1:
        raise ValueError('Choose a known independent phase and positive finite component limit')
    folder, spec, documents, sources = prepare(source, root)
    return await run_prepared(folder, spec, documents, sources, phase, limit=limit, root=root)


async def run_prepared(folder, spec, documents, sources, phase, *, limit=8, root=ROOT):
    """Execute the common frozen retrieval/reader on an explicitly prepared corpus."""
    from lightrag import QueryParam
    from research.stage5_experiments import run_lock

    if phase not in ('dense', 'graph', 'primary', 'secondary'):
        raise ValueError('Unknown independent-experiment phase')
    if limit < 1:
        raise ValueError('Use a positive finite component limit')
    secondary = phase == 'secondary'
    if secondary and not spec['secondary_subset_ids']:
        raise ValueError('The external benchmark has no unplanned secondary-model run')
    client = (SecondaryReaderClient(folder / 'secondary_inference', caps=spec['secondary_caps']) if secondary
              else LocalModelSession(folder / 'inference', caps=spec['caps']))
    if any(count for state, count in client.stats()['states'].items() if state != 'success'):
        raise RuntimeError('Failed or unknown independent requests require explicit audited reconciliation before resuming')
    rag, count = None, 0
    with run_lock(folder):
        write_json(folder / ('secondary_runtime.json' if secondary else 'primary_runtime.json'), verify_runtime(phase, spec, root))
        try:
            if phase in ('dense', 'graph'):
                if phase == 'graph':
                    rag = make_rag(folder / 'graph', 'confirmation', client)
                    await rag.initialize_storages()
                dense = DenseTextIndex(folder / 'dense', corpus_version=content_hash(documents), embed=client.embed,
                    embedding_model='bge-m3-fp16-local', dimension=1024, chunk_tokens=1200, overlap_tokens=100, batch_size=4)
                for doc in documents:
                    stamp = folder / (phase + '_done') / (doc['document_id'] + '.json')
                    if stamp.exists():
                        continue
                    began = time.perf_counter()
                    if rag:
                        await rag.ainsert_custom_chunks(doc['text'], [doc['text']], doc_id=doc['document_id'])
                    else:
                        chunks = dense.chunks(doc['document_id'], doc['text'])
                        if len(chunks) != 1 or chunks[0]['text'] != doc['text']:
                            raise ValueError('The text and graph methods must index the same complete original passage')
                        await dense.index_document(doc['document_id'], doc['text'])
                    write_json(stamp, {'document_id': doc['document_id'], 'text_sha256': doc['text_sha256'],
                                      'elapsed_s': time.perf_counter() - began, 'completed_at': now()})
                    count += 1
                    summarize(folder, spec, client, 'running_' + phase, root)
                    if count >= limit:
                        break
            else:
                if (not (folder / 'graph_quality.json').exists()
                        or len(list((folder / 'dense_done').glob('*.json'))) != len(documents)):
                    raise ValueError('Complete and audit the entire shared independent corpus before answering')
                graph_path = folder / 'graph/confirmation/graph_chunk_entity_relation.graphml'
                if sha256(graph_path) != read(folder / 'graph_quality.json')['graph_sha256']:
                    raise ValueError('The independent graph changed after audit')
                questions = read(folder / 'questions.json')
                if secondary:
                    questions = [q for q in questions if q['id'] in spec['secondary_subset_ids']]
                    if any(not (folder / 'primary' / (q['id'] + '-' + m + '.json')).exists() for q in questions for m in spec['methods']):
                        raise ValueError('Complete the fixed primary subset before second-reader evaluation')
                else:
                    rag = make_rag(folder / 'graph', 'confirmation', client)
                    await rag.initialize_storages()
                    graph = nx.read_graphml(graph_path)
                    dense = DenseTextIndex(folder / 'dense', corpus_version=content_hash(documents), embed=client.embed,
                        embedding_model='bge-m3-fp16-local', dimension=1024, chunk_tokens=1200, overlap_tokens=100, batch_size=4)
                by_document = {row['document_id']: key for key, row in sources.items()}
                for question in questions:
                    methods = sorted(spec['methods'], key=lambda m: content_hash([spec['method_order_seed'], question['id'], m]))
                    for method in methods:
                        path = folder / ('secondary' if secondary else 'primary') / (question['id'] + '-' + method + '.json')
                        if path.exists():
                            continue
                        row = {'question_id': question['id'], 'method': method, 'question_type': question['type'],
                               'reader': 'phi4-mini-q4km' if secondary else 'qwen3-4b-q4km'}
                        if secondary:
                            origin = folder / 'primary' / path.name
                            primary = read(origin)
                            if 'payload' not in primary:
                                write_json(path, {**row, 'error': 'No primary evidence due to a retained retrieval failure',
                                                 'parsed': None, 'primary_sha256': sha256(origin), 'recorded_at': now()})
                                count += 1
                                if count >= limit:
                                    return summarize(folder, spec, client, 'bounded_' + phase, root)
                                continue
                            payload = primary['payload']
                            row['primary_sha256'] = sha256(origin)
                        else:
                            retrieval_file = folder / 'retrieval' / (question['id'] + '.json')
                            if not retrieval_file.exists():
                                retrieval_began = time.perf_counter()
                                try:
                                    raw = await rag.aquery_data(question['question'], QueryParam(enable_rerank=False, **spec['official_retrieval']))
                                except (ValueError, RuntimeError, httpx.HTTPError) as error:
                                    write_json(retrieval_file, {'status': 'failed', 'error': type(error).__name__ + ': ' + str(error)})
                                    raise
                                raw['_experiment_timing'] = {'elapsed_s': time.perf_counter() - retrieval_began,
                                    'scope': 'one shared native retrieval per question, reused by graph method slots; ledger counts actual requests once'}
                                write_json(retrieval_file, raw)
                            raw = read(retrieval_file)
                            data, trace = raw.get('data', {}), {}
                            row['retrieval_sha256'] = sha256(retrieval_file)
                            method_began = time.perf_counter()
                            if method in ('bge', 'hyde'):
                                retrieved = await dense.retrieve(question['question'], 'naive' if method == 'bge' else 'hyde', generate=client.llm)
                                ranking = [by_document[item['document_id']] for item in retrieved['citations']]
                                data, trace = {}, retrieved['query_trace']
                                row['text_retrieval'] = retrieved
                            elif method == 'bm25':
                                ranking, _ = bm25(question['question'], [{'id': key, 'title': value['title'], 'text': value['text']} for key, value in sources.items()], title_weight=2)
                                data, trace = {}, {'generation_requests': 0}
                            elif raw.get('status') == 'success':
                                baseline = [r['chunk_id'] for r in data.get('chunks', [])]
                                ranking, trace = select(question['question'], sources, graph, baseline, method=method, limit=4)
                            else:
                                write_json(path, {**row, 'error': 'Official retrieval failed; retained in planned denominator',
                                                 'parsed': None, 'recorded_at': now()})
                                count += 1
                                if count >= limit:
                                    return summarize(folder, spec, client, 'bounded_' + phase, root)
                                continue
                            payload = pack_sentences(question['question'], sources, ranking, data)
                            row.update(selection=trace, selected_chunks=ranking[:4])
                            row['method_retrieval_elapsed_s'] = time.perf_counter() - method_began
                            row['shared_graph_retrieval_elapsed_s'] = (raw.get('_experiment_timing', {}).get('elapsed_s')
                                if method not in ('bm25', 'bge', 'hyde') else 0.)
                        await answer(client, payload, row, path, secondary=secondary)
                        count += 1
                        summarize(folder, spec, client, 'running_' + phase, root)
                        if count >= limit:
                            return summarize(folder, spec, client, 'bounded_' + phase, root)
        finally:
            if rag:
                await rag.finalize_storages()
        if phase == 'graph' and len(list((folder / 'graph_done').glob('*.json'))) == len(documents):
            audit_graph(folder, sources)
        return summarize(folder, spec, client, 'phase_complete_' + phase, root)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=('hotpotqa', '2wikimultihopqa'))
    parser.add_argument('phase', choices=('prepare', 'dense', 'graph', 'primary', 'secondary'))
    parser.add_argument('--limit', type=int, default=8)
    args = parser.parse_args()
    if args.phase == 'prepare':
        directory, protocol, _, _ = prepare(args.source)
        result = {'id': directory.name, 'questions': protocol['questions'], 'paid_api_requests': 0}
    else:
        result = asyncio.run(run(args.source, args.phase, limit=args.limit))
    print(json.dumps(result, ensure_ascii=False))
