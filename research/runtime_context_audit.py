"""Audit actual indexed-prefix context use before a declared runtime correction."""

import json
import sqlite3
from contextlib import closing
from pathlib import Path

import networkx as nx
import tiktoken

from research.local_graph_runtime import OPTIONS
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def audit():
    # Native LightRAG's inherited tokenizer is gpt-4o-mini/o200k, while corpus
    # chunking and controlled-reader packing explicitly use cl100k_base.
    from lightrag import LightRAG
    native_tokenizer_model = LightRAG.__dataclass_fields__['tiktoken_model_name'].default
    encoder = tiktoken.encoding_for_model(native_tokenizer_model)
    scopes = []
    for path in sorted((ROOT / 'research/completion').glob('public_index_*_graph.json')):
        value = read(path)
        if value.get('indexed_chunks'):
            scopes.append((value['domain'], ROOT / 'data/reproduction_local/public_indexes' / value['id'], 'pub_' + value['id'][:12], value['indexed_chunks']))
    pointer = read(ROOT / 'research/completion/validation_study_pointer.json')
    value = read(ROOT / 'research/completion/validation_study_status.json')
    scopes.append(('validation', ROOT / pointer['folder'], 'shared200', value['graph_documents']))
    reports = []
    for name, folder, workspace, chunks in scopes:
        summary, extracted, embedding = [], [], []
        receipt_hashes = []
        with closing(sqlite3.connect((folder / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
            rows = db.execute('SELECT id,kind,state,receipt_sha256 FROM requests ORDER BY id').fetchall()
        if any(row[2] != 'success' for row in rows):
            raise ValueError('An uncertain original request must be reconciled before the context correction')
        for key, kind, _, digest in rows:
            path = folder / 'inference/requests' / (key + '.json')
            if sha256(path) != digest:
                raise ValueError('Original actual context receipt hash differs')
            item = read(path)
            body = item['request_json']
            receipt_hashes.append(digest)
            if kind == 'embedding':
                embedding += [len(encoder.encode(text, disallowed_special=())) for text in body['input']]
            elif 'response_format' not in body:
                summary.append(len(encoder.encode('\n'.join(row['content'] for row in body['messages']), disallowed_special=())))
            else:
                output = json.loads(item['response_json']['choices'][0]['message']['content'])
                for kind in ('entities', 'relationships'):
                    extracted += [len(encoder.encode(row['description'], disallowed_special=())) for row in output.get(kind, [])]
        graph_path = folder / 'graph' / workspace / 'graph_chunk_entity_relation.graphml'
        graph = nx.read_graphml(graph_path)
        descriptions = [len(encoder.encode(row.get('description', ''), disallowed_special=()))
                        for _, row in list(graph.nodes(data=True)) + [(str(a) + '->' + str(b), row) for a, b, row in graph.edges(data=True)]]
        report = {'name': name, 'folder': folder.relative_to(ROOT).as_posix(), 'completed_chunks': chunks,
                  'actual_receipts_verified': len(rows), 'receipt_hashes_sha256': content_hash(receipt_hashes),
                  'graph_sha256': sha256(graph_path), 'actual_summary_requests': len(summary),
                  'max_actual_summary_prompt_tokens': max(summary, default=0),
                  'max_actual_extracted_description_tokens': max(extracted, default=0),
                  'max_actual_embedding_input_tokens_per_text': max(embedding, default=0),
                  'max_stored_description_tokens': max(descriptions, default=0)}
        report['observed_values_fit_new_limit'] = max(summary + extracted + embedding + descriptions, default=0) < 4000
        reports.append(report)
    result = {'observed_budget_checks_passed': bool(reports) and all(row['observed_values_fit_new_limit'] for row in reports),
              'old_native_summary_context': 12000, 'new_native_summary_context': 4000, 'server_context_tokens': 8192,
              'native_tokenizer': encoder.name, 'corpus_and_controlled_reader_tokenizer': 'cl100k_base',
              'native_tokenizer_model': native_tokenizer_model,
              'explicit_graph_options': OPTIONS,
              'scopes': reports, 'historical_bitwise_rebuild_replay_passed': False,
              'replay_limitation': 'Native description-set iteration changes serialized embedding input order between Python processes; exact cached replay failed and logs are retained. No order-equivalent text was substituted for an exact model input.',
              'correction_scope': 'new indexing components only; frozen earlier graph prefix retained and explicitly identified',
              'formal_paper_outcomes_at_correction': 0, 'validation_answers_at_correction': 0,
              'new_model_requests': 0, 'paid_api_requests': 0, 'checked_at': now(), 'audit_source_sha256': sha256(Path(__file__))}
    write_json(ROOT / 'research/completion/runtime_context_audit.json', result)
    if not result['observed_budget_checks_passed']:
        raise ValueError('A completed original context exceeded the proposed limit; do not silently carry it forward')
    return result


if __name__ == '__main__':
    value = audit()
    print(json.dumps(value, ensure_ascii=False))
