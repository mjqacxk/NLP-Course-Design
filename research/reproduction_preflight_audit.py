"""Verify full local preflight storage and answer from retrieved original sentences."""

import argparse
import asyncio
import copy
import json
from collections import Counter
from pathlib import Path

import networkx as nx
import tiktoken

from backend.config import ROOT
from research.chronology_study import STRONG_SYSTEM
from research.hotpot_qa_core import official_metrics
from research.local_qa_study import parse, score_answer
from research.local_reproduction_client import ANSWER_SCHEMA, LocalReproductionClient
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def original_sources(folder):
    from lightrag.utils import sanitize_text_for_encoding
    from lightrag.utils_pipeline import make_custom_chunk_id
    originals = read(ROOT / 'data/large_local_studies/6467fa8d4c61772668098782/questions.json')
    by_origin = {doc['id']: doc for question in originals for doc in question['documents']}
    sources = {}
    for index, document in enumerate(read(folder / 'documents.json')):
        content = sanitize_text_for_encoding(document['text'])
        key = make_custom_chunk_id(document['document_id'], content)
        original = by_origin[document['origin_id']]
        if document['text'] != original['title'] + '\n' + original['text']:
            raise ValueError('Preflight source text differs from frozen original')
        sources[key] = {**document, 'sentences': original['sentences'], 'source_index': index}
    return sources


def pack_sentences(question, sources, ranking, data, token_cap=4000):
    encoder = tiktoken.get_encoding('cl100k_base')
    statements = []
    visible = set(ranking)
    for kind in ('entities', 'relationships'):
        for row in data.get(kind, []):
            ids = row.get('source_id', '').split('<SEP>')
            known = [key for key in ids if key in visible]
            if not known:
                continue
            value = {'kind': kind, 'name': row.get('entity_name'), 'source': row.get('src_id'), 'target': row.get('tgt_id'),
                     'description': row.get('description', ''), 'original_chunk_ids': known}
            if len(encoder.encode(json.dumps(statements + [value]), disallowed_special=())) <= 600:
                statements.append(value)
    evidence = []
    for key in ranking[:4]:
        if key not in sources:
            raise ValueError('Unknown retrieval source')
        source = sources[key]
        for index, sentence in enumerate(source['sentences']):
            row = {'id': f'S{source["source_index"]}:{index}', 'title': source['title'], 'text': sentence,
                   'sentence_index': index, 'document_id': source['origin_id']}
            if len(encoder.encode(json.dumps({'evidence': evidence + [row], 'graph': statements}), disallowed_special=())) <= token_cap:
                evidence.append(row)
    return {'question': question, 'evidence': evidence, 'graph': statements}


async def run(folder):
    protocol = read(folder / 'protocol.json')
    if len(list((folder / 'indexed').glob('*.json'))) != 200:
        raise ValueError('Complete200 shared graph sources before final preflight audit')
    if any(sha256(ROOT / name) != checksum for name, checksum in protocol['spec']['code_sha256'].items()):
        raise ValueError('Preflight frozen code changed')
    sources = original_sources(folder)
    graph_dir = folder / 'graph/shared200'
    graph = nx.read_graphml(graph_dir / 'graph_chunk_entity_relation.graphml')
    chunks = read(graph_dir / 'kv_store_text_chunks.json')
    if set(chunks) != set(sources):
        raise ValueError('Official persisted chunk set differs from original200 sources')
    for key, value in chunks.items():
        if value['content'] != sources[key]['text']:
            raise ValueError('Persisted original chunk content differs')
    unknown_nodes = [(key, cid) for key, data in graph.nodes(data=True) for cid in data.get('source_id', '').split('<SEP>') if cid not in sources]
    unknown_edges = [(a, b, cid) for a, b, data in graph.edges(data=True) for cid in data.get('source_id', '').split('<SEP>') if cid not in sources]
    if unknown_nodes or unknown_edges:
        raise ValueError('Untracked official graph provenance')
    profile = read(ROOT / 'research/completion/query_profile_pointer.json')
    if profile['parent_id'] != folder.name:
        raise ValueError('Explicit context profile belongs to another graph')
    query_folder = ROOT / profile['folder']
    audit_folder = folder / 'audit_context800'
    spec = {'parent_sha256': sha256(folder / 'protocol.json'), 'code_sha256': sha256(Path(__file__)),
            'query_profile_sha256': sha256(query_folder / 'protocol.json'),
            'scope': 'Functional development only,5 already-exposed questions x5 official modes',
            'schema_citations': 'dynamic allowed original sentence IDs', 'token_cap': 4000, 'max_sources': 4,
            'raw_queries_must_exist': True, 'independent_test': False}
    if (audit_folder / 'protocol.json').exists() and read(audit_folder / 'protocol.json')['spec'] != spec:
        raise ValueError('Preflight audit protocol changed')
    if not (audit_folder / 'protocol.json').exists():
        write_json(audit_folder / 'protocol.json', {'id': content_hash(spec), 'spec': spec, 'frozen_at': now()})
    client = LocalReproductionClient(folder / 'inference', caps=protocol['spec']['local_caps'])
    evaluator_meta = read(ROOT / 'research/hotpot_model_pilot/evaluator-source.json')
    evaluator = official_metrics(ROOT / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py', evaluator_meta['sha256'])
    refs = read(ROOT / 'data/large_local_studies/6467fa8d4c61772668098782/references.json')
    results = []
    for question in read(folder / 'questions.json'):
        for mode in ('naive', 'local', 'global', 'hybrid', 'mix'):
            path = audit_folder / 'answers' / (question['id'] + '-' + mode + '.json')
            if path.exists():
                results.append(read(path))
                continue
            query_path = query_folder / 'queries' / (question['id'] + '-' + mode + '.json')
            query = read(query_path)
            raw = query['retrieval']
            if raw.get('status') != 'success':
                raise ValueError('Official mode query did not succeed: ' + mode)
            ranking = [row['chunk_id'] for row in raw.get('data', {}).get('chunks', [])]
            if not ranking:
                raise ValueError('Official mode returned no original chunks: ' + mode)
            payload = pack_sentences(question['question'], sources, ranking, raw['data'])
            schema = copy.deepcopy(ANSWER_SCHEMA)
            schema['properties']['citations']['items'] = {'type': 'string', 'enum': [row['id'] for row in payload['evidence']]}
            output = await asyncio.to_thread(client.chat, [{'role': 'system', 'content': STRONG_SYSTEM},
                                                          {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}],
                                            schema=schema, max_tokens=256)
            value, error = None, None
            try:
                value = parse(output, payload['evidence'])
            except (TypeError, ValueError) as exc:
                error = str(exc)
            result = {'question_id': question['id'], 'mode': mode, 'parsed': value, 'raw_answer': output,
                      'parse_error': error, 'retrieval_sha256': sha256(query_path), 'payload': payload,
                      **score_answer(value, payload['evidence'], refs[question['id']], evaluator),
                      'independent_test': False, 'recorded_at': now()}
            write_json(path, result)
            results.append(result)
    report = {'id': folder.name, 'checked_at': now(), 'original_chunks_verified': len(sources),
              'entities': len(graph), 'relations': graph.number_of_edges(), 'isolated_entities': nx.number_of_isolates(graph),
              'casefold_name_duplicates': {key: count for key, count in Counter(name.casefold() for name in graph).items() if count > 1},
              'unknown_node_sources': len(unknown_nodes), 'unknown_edge_sources': len(unknown_edges),
              'stored_raw_queries': len(list((folder / 'queries').glob('*-official.json'))), 'answer_tasks': len(results),
              'valid_format_and_citation_identity': sum(row['citation_identity_valid'] for row in results),
              'by_mode': {mode: {'n': len(rows := [row for row in results if row['mode'] == mode]),
                               'answer_f1': sum(row['answer_f1'] for row in rows) / len(rows),
                               'support_f1': sum(row['support_f1'] for row in rows) / len(rows)}
                          for mode in ('naive', 'local', 'global', 'hybrid', 'mix')},
              'development_only': True, 'complete': len(results) == 25,
              'quality_claim': 'Scores diagnose exposed development questions; no independent quality or paper claim',
              'paid_api_requests': 0, 'usage': client.stats()}
    write_json(audit_folder / 'summary.json', report)
    write_json(ROOT / 'research/completion/preflight_audit.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    pointer = read(ROOT / 'research/completion/preflight_pointer.json')
    from research.stage5_experiments import run_lock
    folder = ROOT / pointer['folder']
    with run_lock(folder):
        print(json.dumps(asyncio.run(run(folder)), ensure_ascii=False))


if __name__ == '__main__':
    main()
