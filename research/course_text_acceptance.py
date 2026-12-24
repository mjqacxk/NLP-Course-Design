"""Verify full-course vector provenance and run a frozen page-location diagnostic."""

import json
import sqlite3
from contextlib import closing

import numpy as np

from backend.course_text_index import CourseTextIndex, index_folder, read_json, root_folder
from backend.text_baseline import rrf, tokens
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.structured_claim_study import OUT


def verify_embeddings(target, index):
    inference = target / 'build_inference'
    with closing(sqlite3.connect((inference / 'ledger.sqlite').resolve().as_uri() + '?mode=ro', uri=True)) as db:
        rows = db.execute("SELECT id,state,receipt_sha256 FROM requests").fetchall()
    endpoint = 'http://127.0.0.1:8779/v1/embeddings'
    receipts = {key: (state, checksum) for key, state, checksum in rows}
    batch_size = read_json(target / 'protocol.json')['spec']['batch']
    visited = set()
    for offset in range(0, len(index.sources), batch_size):
        sources = index.sources[offset:offset + batch_size]
        body = {'model': index.scope['model'], 'input': [source['text'] for source in sources], 'encoding_format': 'float'}
        key = content_hash([endpoint, body])
        path = inference / 'requests' / f'{key}.json'
        if receipts[key] != ('success', sha256(path)):
            raise ValueError('Embedding receipt does not match its ledger')
        receipt = read_json(path)
        if receipt['endpoint'] != endpoint or receipt['request_json'] != body:
            raise ValueError('Embedding request does not match OCR sources')
        data = sorted(receipt['response_json']['data'], key=lambda row: row['index'])
        vectors = np.asarray([row['embedding'] for row in data], dtype=np.float32)
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.allclose(vectors, index.vectors[offset:offset + len(sources)], atol=1e-7, rtol=0):
            raise ValueError('Stored vectors differ from saved model output')
        visited.add(key)
    if visited != set(receipts):
        raise ValueError('Unexpected embedding receipt')
    return len(visited)


def run():
    ident = read_json(root_folder(ROOT) / 'prepared.json')['id']
    target = index_folder(ROOT, ident)
    index = CourseTextIndex(target)
    receipts = verify_embeddings(target, index)
    study = OUT / read_json(OUT / 'pointer.json')['id']
    fields = read_json(study / 'fields.json')
    if content_hash(fields) != read_json(study / 'protocol.json')['spec']['fields_sha256']:
        raise ValueError('Location diagnostic differs from frozen inputs')
    queries = [(name, row['question'], row['source']['chunk_id']) for name, row in fields.items()]
    caps = {'requests': (len(queries) + 3) // 4, 'input_tokens': 8192 * ((len(queries) + 3) // 4), 'output_tokens': 0}
    model = LocalModelSession(target / 'acceptance_inference' / content_hash(queries)[:16], caps=caps)
    vectors = model.embed_sync([query for _, query, _ in queries])
    observations = []
    with closing(sqlite3.connect(':memory:')) as db:
        db.execute("CREATE VIRTUAL TABLE baseline USING fts5(id UNINDEXED,terms)")
        db.executemany("INSERT INTO baseline VALUES (?,?)",
                       [(s['chunk_id'], ' '.join(tokens(s['text']))) for s in index.sources])
        for (name, query, expected), vector in zip(queries, vectors, strict=True):
            expression = ' OR '.join('"' + token + '"' for token in sorted(set(tokens(query))))
            bm25 = [row[0] for row in db.execute(
                'SELECT id FROM baseline WHERE baseline MATCH ? ORDER BY bm25(baseline),id LIMIT 30', (expression,))]
            dense = [row['chunk_id'] for row in index.search(vector, limit=30)]
            rankings = {'bm25': bm25, 'bge': dense, 'rrf': rrf(bm25, dense)}
            observations.append({'id': name, 'query': query, 'expected': expected,
                                 'rankings': {method: {'rank': rows.index(expected) + 1 if expected in rows else None,
                                                       'top5': rows[:5]} for method, rows in rankings.items()}})
    hit_at5 = {method: sum((row['rankings'][method]['rank'] or 999) <= 5 for row in observations)
               for method in ('bm25', 'bge', 'rrf')}
    result = {'at': now(), 'index': index.scope, 'build_receipts_verified': receipts, 'vectors_verified': len(index.sources),
              'dataset': study.name, 'questions': len(queries), 'hit_at5': hit_at5, 'observations': observations,
              'usage': model.stats(),
              'scope': 'Source-locator diagnostics. One frozen expected OCR page per question. Other pages may also be relevant.'}
    write_json(target / 'acceptance.json', result)
    print(json.dumps({key: value for key, value in result.items() if key != 'observations'}, ensure_ascii=False))


if __name__ == '__main__':
    run()
