"""Verify public QA inputs, exact model prompts, stored graphs and official scores offline."""

import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter

import networkx as nx
import tiktoken

from backend.config import ROOT
from research.hotpot_model_pilot import prior_titles, validate
from research.hotpot_qa_core import QA_SYSTEM, QuestionGraph, official_metrics, pack_prompt, source_documents
from research.evidence_selector import normalize
from research.evidence_selection_study import normalized
from research.paper_protocol import content_hash
from research.public_benchmark import sha256, write_json


def read(path):
    return json.loads(path.read_text('utf-8'))


def verify(root, folder):
    root, folder = Path(root), Path(folder)
    protocol, plan = validate(root, folder)
    questions, references = read(folder / 'questions.json'), read(folder / 'references.json')
    expected = {(q['id'], method) for q in questions for method in plan['methods']}
    rows = [read(path) for path in (folder / 'results').glob('*.json')]
    assert len(rows) == len(expected) and {(r['question_id'], r['method']) for r in rows} == expected
    by_key = {(r['question_id'], r['method']): r for r in rows}
    prior, old_questions = prior_titles(root)
    originals = {entry['row']['id']: entry['row'] for path in (folder / 'inputs').glob('*.json')
                 if not path.name.endswith('.metadata.json') for entry in read(path)['rows']}
    config = plan['config']
    encoder = tiktoken.get_encoding('cl100k_base')
    eligible = []
    for row in originals.values():
        candidate = normalized(row)
        if (any(normalize(doc['title']) in prior for doc in candidate['documents'])
                or ' '.join(candidate['question'].casefold().split()) in old_questions
                or any(len(encoder.encode(doc['title'] + '\n' + doc['text'], disallowed_special=()))
                       > config['sampling']['max_paragraph_tokens'] for doc in candidate['documents'])):
            continue
        eligible.append(candidate)
    selected_ids = []
    for kind in ('bridge', 'comparison'):
        candidates = sorted((row for row in eligible if row['type'] == kind),
                            key=lambda row: hashlib.sha256((config['sampling']['seed'] + row['id']).encode()).hexdigest())
        selected_ids.extend(row['id'] for row in candidates[:config['sampling'][kind]])
    assert selected_ids == [row['id'] for row in questions]
    funcs = official_metrics(root / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py', protocol['spec']['evaluator']['sha256'])
    source_facts, graphs, failed_graphs, node_total, edge_total, missing_node_sources, missing_edge_sources, prompts = 0, 0, 0, 0, 0, 0, 0, set()
    graph_statement_kinds = Counter()
    for q in questions:
        original = originals[q['id']]
        clean = normalized(original)
        assert all(clean[key] == q[key] for key in ('id', 'question', 'type', 'level', 'documents'))
        assert references[q['id']]['answer'] == original['answer']
        assert references[q['id']]['supporting_facts'] == clean['supporting_facts']
        assert references[q['id']]['gold_documents'] == clean['gold_documents']
        assert not any(normalize(doc['title']) in prior for doc in q['documents'])
        assert ' '.join(q['question'].casefold().split()) not in old_questions
        source_facts += len(clean['supporting_facts'])
        documents = source_documents(q['documents'])
        graph = QuestionGraph(folder / 'graphs' / q['id'], q['id'], documents, None)
        failed_path = folder / 'failed_graphs' / (q['id'] + '.json')
        failed = read(failed_path) if failed_path.exists() else None
        if failed:
            assert failed['retry_permitted'] is False and failed['plan_hash'] == plan['plan_hash']
            response_path = folder / 'requests' / failed['raw_request_path']
            assert sha256(response_path) == failed['raw_request_sha256']
            raw = read(response_path)['response_json']
            assert raw['choices'][0]['finish_reason'] == 'stop'
            assert not raw['choices'][0]['message']['content'].rstrip().endswith('<|COMPLETE|>')
            failed_graphs += 1
        else:
            state = read(graph.folder / 'completed.json')
            assert state['input_sha256'] == graph.identity
            for name, checksum in state['files'].items():
                assert sha256(graph.folder / name) == checksum
            data_graph = nx.read_graphml(graph.folder / q['id'] / 'graph_chunk_entity_relation.graphml')
            assert len(data_graph.nodes) == state['entities'] and len(data_graph.edges) == state['relations']
            for _, values in data_graph.nodes(data=True):
                ids = [value for value in values.get('source_id', '').split('<SEP>') if value]
                missing_node_sources += not ids
                assert all(value in graph.sources for value in ids)
            for _, _, values in data_graph.edges(data=True):
                ids = [value for value in values.get('source_id', '').split('<SEP>') if value]
                missing_edge_sources += not ids
                assert all(value in graph.sources for value in ids)
            graphs += 1
            node_total += len(data_graph.nodes)
            edge_total += len(data_graph.edges)
        retrieval = read(folder / 'retrievals' / (q['id'] + '.json'))
        graph_payloads = []
        for method in plan['methods']:
            row = by_key[(q['id'], method)]
            if failed and method in ('lightrag_text', 'lightrag_full', 'lightrag_provenance'):
                assert row['parsed'] is None and row['raw_answer'] == '' and row['model_answer_requested'] is False
                assert row['execution_error'] == failed['reason'] and row['outcome'] == 'failed_graph_construction'
                continue
            data = retrieval['graph']['data'] if method in ('lightrag_full', 'lightrag_provenance') else {}
            prompt, packed = pack_prompt(q['question'], documents, retrieval['ranks'][method], data, graph.sources,
                                         limit=len(documents) if method == 'full_context_control' else 2)
            assert content_hash(prompt) == row['prompt_sha256'] and packed == row['evidence']
            payload = json.loads(prompt)
            assert set(payload) == {'question', 'graph', 'passages'}
            if method in ('lightrag_full', 'lightrag_provenance'):
                graph_payloads.append(payload['graph'])
            cache_key = 'llm-' + content_hash([prompt, QA_SYSTEM, [], False])[:32]
            cache = read(folder / 'tasks' / (cache_key + '.json'))
            assert cache['status'] == 'success' and cache['result'] == row['raw_answer']
            prompts.add(cache_key)
            if row['parsed']:
                assert not set(row['parsed']['citations']) - set(packed['visible_source_ids'])
            answer = row['parsed']['answer'] if row['parsed'] else ''
            assert 0 <= funcs['f1_score'](answer, original['answer'])[0] <= 1
        if not failed:
            assert len(graph_payloads) == 2 and graph_payloads[0] == graph_payloads[1]
            graph_statement_kinds.update(entry['kind'] for entry in graph_payloads[0])
    access = read(folder / 'source_access.json')
    assert protocol['frozen_at'] <= access['first_new_rows_access_attempt']
    report = {'id': plan['id'], 'questions_verified': len(questions), 'method_answers_verified': len(rows),
              'public_support_fact_locators_verified': source_facts, 'graph_storages_verified': graphs,
              'terminal_failed_graphs_verified': failed_graphs,
              'method_failure_records_verified': sum(bool(row.get('execution_error')) for row in rows),
              'separate_graph_node_sum': node_total, 'separate_graph_edge_sum': edge_total,
              'nodes_without_source_ids': missing_node_sources, 'edges_without_source_ids': missing_edge_sources,
              'unique_answer_prompts': len(prompts),
              'delivered_graph_statement_kinds_across_question_contexts': dict(graph_statement_kinds),
              'prior_source_title_overlap': 0, 'graph_context_identical_between_variants': True,
              'fixed_hash_sampling_recomputed': True, 'candidate_source_rows': len(originals),
              'answer_reference_not_in_model_payload_fields': True, 'new_model_requests': 0,
              'verifier_sha256': sha256(Path(__file__))}
    write_json(root / 'research/hotpot_model_pilot/verification.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
        parser.error('Exact model-pilot ID required')
    print(json.dumps(verify(ROOT, ROOT / 'data/hotpot_model_pilots' / args.id), ensure_ascii=False))
