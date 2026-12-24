"""Replay a paused graph snapshot with three bounded, local evidence policies."""

import argparse
import base64
import copy
import json
import sqlite3
import time
from collections import Counter
from contextlib import closing

import httpx
import networkx as nx
import numpy as np

from research.chronology_study import evaluator
from research.evidence_group_study import SYSTEM, query_vectors, read, source_inputs
from research.evidence_groups import PARAMETERS as WINDOW_PARAMETERS, cost
from research.evidence_question_bank import locate
from research.four_domain_mini import require_model
from research.hotpot_model_analysis import paired
from research.local_qa_study import parse
from research.local_reproduction_client import ANSWER_SCHEMA, LocalReproductionClient
from research.paper_protocol import content_hash
from research.protected_evidence import METHODS, PARAMETERS, policies
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock

PARENT = ROOT / 'data/reproduction_local/validation/a50cb0bdd228f8d39dd38612'
GRAPH = PARENT / 'graph/shared200'
DEVELOPMENT = ROOT / 'data/reproduction_local/evidence_group_studies/aa818a0dd5a631f0eb2c8ee8'
REPORT = ROOT / 'research/protected_evidence_study'
CAPS = {'requests': 240, 'input_tokens': 1_966_080, 'output_tokens': 50_000}
OUTPUT_LIMIT = 192
CODE = ('research/protected_evidence.py', 'research/protected_evidence_study.py', 'research/evidence_groups.py',
        'research/evidence_selector.py', 'research/evidence_group_study.py', 'research/local_reproduction_client.py',
        'research/local_qa_study.py', 'research/hotpot_model_analysis.py', 'research/lexical_study.py')


def replay_development():
    cases = read(DEVELOPMENT / 'cases.json')
    vectors = query_vectors(row['question'] for row in cases)
    by_domain = {domain: source_inputs(domain) for domain in {row['domain'] for row in cases}}
    result = []
    for case in cases:
        sources, graph, rows, matrix = by_domain[case['domain']]
        ranking = [rows[i]['__id__'] for i in np.argsort(-(matrix @ vectors[case['question']]), kind='stable')]
        evidence = policies(case['question'], sources, graph, ranking)
        anchor = case['support_spans']
        covered = {}
        for method, record in evidence.items():
            covered[method] = any(row['chunk_id'] in anchor and row['start'] <= anchor[row['chunk_id']]['start']
                                  and row['end'] >= anchor[row['chunk_id']]['end'] for row in record['evidence'])
        old = read(DEVELOPMENT / 'evidence' / case['id'] / 'graph_groups.json')['evidence']
        old_covered = any(row['chunk_id'] in anchor and row['start'] <= anchor[row['chunk_id']]['start']
                          and row['end'] >= anchor[row['chunk_id']]['end'] for row in old)
        result.append({'id': case['id'], 'old_graph_covered': old_covered, 'covered': covered,
                       'new_graph_extension': evidence['graph_extension']['extension']})
    write_json(REPORT / 'development_replay.json', {'cases': 24, 'model_calls': 0,
               'old_graph_covered': sum(row['old_graph_covered'] for row in result),
               'new_coverage': {m: sum(row['covered'][m] for row in result) for m in METHODS}, 'rows': result})


def freeze():
    all_sources = read(PARENT / 'sources.json')
    kv = read(GRAPH / 'kv_store_text_chunks.json')
    vectors = read(GRAPH / 'vdb_chunks.json')
    keys = [row['__id__'] for row in vectors['data']]
    if len(keys) != len(kv) or set(keys) != set(kv) or vectors['embedding_dim'] != 1024:
        raise ValueError('The read-only graph and vector snapshots differ')
    sources = {key: all_sources[key] for key in keys}
    if any(kv[key]['content'] != sources[key]['text'] for key in keys):
        raise ValueError('Original source text differs from snapshot')
    graph = nx.read_graphml(GRAPH / 'graph_chunk_entity_relation.graphml')
    matrix = np.frombuffer(base64.b64decode(vectors['matrix']), dtype=np.float32).reshape(len(keys), 1024)
    titles = {row['title']: key for key, row in sources.items()}
    if len(titles) != len(keys):
        raise ValueError('Snapshot contains ambiguous source titles')
    parent_refs = read(PARENT / 'references.json')
    questions = []
    references = {}
    for row in read(PARENT / 'questions.json'):
        ref = parent_refs[row['id']]
        if not set(ref['gold_documents']) <= titles.keys():
            continue
        spans = []
        for title, index in ref['supporting_facts']:
            key = titles[title]
            sentence = sources[key]['sentences'][index]
            span = locate(sources[key]['text'], sentence)
            if span is None:
                raise ValueError('Publisher evidence must map to the persisted original passage: ' + row['id'])
            spans.append({'chunk_id': key, 'sentence_index': index, 'start': span['start'], 'end': span['end']})
        questions.append({key: row[key] for key in ('id', 'question', 'type')})
        references[row['id']] = {**ref, 'spans': spans}
    spec = {'scope': 'comparison-only subset of an earlier frozen, unscored validation cohort; not a final test',
            'eligibility': 'all questions with all publisher gold documents already in the paused snapshot',
            'question_sha256': content_hash(questions), 'reference_sha256': content_hash(references),
            'methods': METHODS, 'primary': 'graph_extension minus text_extension HotpotQA answer F1',
            'fixed_parameters': PARAMETERS, 'vector_window_parameters': WINDOW_PARAMETERS,
            'caps': CAPS, 'system': SYSTEM, 'max_output_tokens': OUTPUT_LIMIT, 'paid_api_requests_cap': 0,
            'model': read(ROOT / 'data/local_runtime/runtime_spec.json')['model'],
            'embedding': read(ROOT / 'research/completion/local_embedding_spec.json'),
            'code_sha256': {name: sha256(ROOT / name) for name in CODE},
            'source_hashes': {path.relative_to(ROOT).as_posix(): sha256(path) for path in (
                PARENT / 'questions.json', PARENT / 'references.json', PARENT / 'sources.json',
                GRAPH / 'graph_chunk_entity_relation.graphml', GRAPH / 'kv_store_text_chunks.json', GRAPH / 'vdb_chunks.json')},
            'snapshot_chunks': len(sources), 'snapshot_entities': len(graph), 'snapshot_relations': graph.number_of_edges(),
            'reader_inputs': 'question and exact source windows; no support labels, reference answers, or graph descriptions'}
    target = ROOT / 'data/reproduction_local/protected_evidence_studies' / content_hash(spec)[:24]
    if not (target / 'protocol.json').exists():
        write_json(target / 'questions.json', questions)
        write_json(target / 'references.json', references)
        write_json(target / 'protocol.json', {'id': target.name, 'spec': spec, 'frozen_at': now()})
    elif content_hash(read(target / 'questions.json')) != spec['question_sha256'] or (
            content_hash(read(target / 'references.json')) != spec['reference_sha256']):
        raise ValueError('Frozen question or reference changed')
    write_json(REPORT / 'pointer.json', {'id': target.name, 'folder': target.relative_to(ROOT).as_posix()})
    return target, questions, references, sources, graph, keys, matrix


def score(evidence, parsed, ref, metric):
    def identity(span):
        return span['chunk_id'], span['sentence_index'], span['start'], span['end']

    gold = {identity(span) for span in ref['spans']}

    def hits(rows):
        return {identity(s) for row in rows for s in ref['spans']
                if row['chunk_id'] == s['chunk_id'] and row['start'] <= s['start'] and row['end'] >= s['end']}

    cited = {key for key in parsed['citations']} if parsed else set()
    answer = parsed['answer'] if parsed else ''
    return {'answer_f1': metric['f1_score'](answer, ref['reference_answer'])[0],
            'answer_em': metric['exact_match_score'](answer, ref['reference_answer']),
            'all_support_retrieved': gold <= hits(evidence),
            'all_support_cited': gold <= hits(row for row in evidence if row['id'] in cited)}


def report(target, questions, references, client):
    records = [read(path) for path in sorted((target / 'answers').glob('*/*.json'))]
    totals = {}
    for method in METHODS:
        rows = [row for row in records if row['method'] == method]
        if rows:
            totals[method] = {'n': len(rows), 'failures': sum(bool(row['error']) for row in rows),
                              'extensions': sum(bool(row['extension']) for row in rows),
                              'mean_answer_f1': float(np.mean([row['answer_f1'] for row in rows])),
                              'mean_context_tokens': float(np.mean([cost(row['evidence']) for row in rows])),
                              'all_support_retrieved': sum(row['all_support_retrieved'] for row in rows),
                              'all_support_cited': sum(row['all_support_cited'] for row in rows)}
    complete = len(records) == len(questions) * len(METHODS)
    result = {'id': target.name, 'cases': len(questions), 'types': Counter(row['type'] for row in questions),
              'completed_slots': len(records), 'planned_slots': len(questions) * len(METHODS), 'complete': complete,
              'totals': totals, 'usage': client.stats(), 'updated_at': now()}
    if complete:
        result['paired_f1'] = {control: paired(records, questions, references, 'graph_extension', control, metric='answer_f1')
                               for control in ('text_extension', 'vector')}
    write_json(target / 'status.json', result)
    write_json(REPORT / 'status.json', result)
    return result


def run(target, questions, references, sources, graph, keys, matrix):
    require_model(8777, 'qwen3-4b-q4km')
    require_model(8779, 'bge-m3-fp16-local')
    client = LocalReproductionClient(target / 'inference', caps=CAPS)
    metric = evaluator(ROOT)
    for question in questions:
        ident = question['id']
        task = target / 'evidence' / (ident + '.json')
        if not task.exists():
            start = time.perf_counter()
            query_vector = client.embed_sync([question['question']])[0]
            ranking = [keys[i] for i in np.argsort(-(matrix @ query_vector), kind='stable')]
            selected = policies(question['question'], sources, graph, ranking, cap=PARAMETERS['context_tokens'])
            write_json(task, {'policies': selected, 'ranking': ranking[:WINDOW_PARAMETERS['candidate_chunks']],
                              'retrieval_and_selection_seconds': time.perf_counter() - start})
        selected = read(task)['policies']
        for method in sorted(METHODS, key=lambda m: content_hash([ident, m])):
            path = target / 'answers' / ident / (method + '.json')
            if path.exists():
                continue
            value = selected[method]
            evidence = value['evidence']
            schema = copy.deepcopy(ANSWER_SCHEMA)
            schema['properties']['citations']['items'] = {'type': 'string', 'enum': [row['id'] for row in evidence]}
            messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': json.dumps(
                {'question': question['question'], 'evidence': evidence}, ensure_ascii=False)}]
            error = raw = parsed = None
            try:
                raw = client.chat(messages, schema=schema, max_tokens=OUTPUT_LIMIT)
                parsed = parse(raw, evidence)
            except (ValueError, RuntimeError, httpx.HTTPError) as exc:
                error = str(exc)
            write_json(path, {'question_id': ident, 'method': method, **value, 'raw': raw, 'parsed': parsed,
                              'error': error, 'messages_sha256': content_hash(messages),
                              **score(evidence, parsed, references[ident], metric)})
        result = report(target, questions, references, client)
        print(result['completed_slots'], '/', result['planned_slots'], flush=True)
    return result


def verify(target, questions, references, sources):
    metric = evaluator(ROOT)
    with closing(sqlite3.connect((target / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        ledger = db.execute('SELECT id,kind,state,receipt_sha256 FROM requests').fetchall()
    responses = {}
    for ident, kind, state, digest in ledger:
        path = target / 'inference/requests' / (ident + '.json')
        if sha256(path) != digest:
            raise ValueError('Model receipt digest differs')
        row = read(path)
        if row['paid_api'] or not row['endpoint'].startswith('http://127.0.0.1:'):
            raise ValueError('Unexpected provider')
        if kind == 'llm' and state == 'success':
            messages = row['request_json']['messages']
            responses[content_hash(messages)] = (messages, row['response_json']['choices'][0]['message']['content'])
    verified = 0
    for q in questions:
        retrieval = read(target / 'evidence' / (q['id'] + '.json'))
        base = retrieval['policies']['vector']['evidence']
        for method in METHODS:
            r = read(target / 'answers' / q['id'] / (method + '.json'))
            evidence = r['evidence']
            assert evidence == retrieval['policies'][method]['evidence'] and evidence[:len(base)] == base
            assert cost(evidence) <= PARAMETERS['context_tokens'] and len(evidence) <= len(base) + 1
            assert all(sources[w['chunk_id']]['text'][w['start']:w['end']] == w['text'] for w in evidence)
            if len(evidence) > len(base):
                assert evidence[-1]['chunk_id'] not in retrieval['ranking']
            if r['parsed']:
                messages, raw = responses[r['messages_sha256']]
                assert raw == r['raw'] and parse(raw, evidence) == r['parsed']
                assert json.loads(messages[-1]['content']) == {'question': q['question'], 'evidence': evidence}
                verified += 1
            assert all(r[k] == v for k, v in score(evidence, r['parsed'], references[q['id']], metric).items())
    result = {'answer_slots_verified': len(questions) * len(METHODS), 'responses_matched': verified,
              'model_receipts_verified': len(ledger), 'cloud_requests': 0, 'verified_at': now()}
    write_json(REPORT / 'verification.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('replay', 'prepare', 'run', 'verify'))
    args = parser.parse_args()
    if args.phase == 'replay':
        replay_development()
        return
    target, questions, references, sources, graph, keys, matrix = freeze()
    if args.phase == 'prepare':
        print(target.name, len(questions), Counter(row['type'] for row in questions))
    elif args.phase == 'verify':
        print(verify(target, questions, references, sources))
    else:
        with run_lock(target):
            result = run(target, questions, references, sources, graph, keys, matrix)
        print(json.dumps({k: v for k, v in result.items() if k != 'paired_f1'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
