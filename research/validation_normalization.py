"""Versioned preprocessing repair; reuse only byte-verified unaffected prefix."""

import json
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np

from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def canonical_text(text):
    from lightrag.utils import sanitize_text_for_encoding
    # Native insertion and dense chunking sanitize again. Nested HTML escapes
    # must reach a fixed point before IDs are frozen for either mechanism.
    for _ in range(8):
        clean = sanitize_text_for_encoding(text)
        if clean == text:
            return clean
        text = clean
    raise ValueError('Official text normalization did not reach a stable form')


def import_prefix(root, folder, documents, sources):
    descriptor = root / 'research/completion/validation_normalization_parent.json'
    parent_spec = read(descriptor)
    parent = root / parent_spec['parent_folder']
    stamp = folder / 'import_manifest.json'
    if stamp.exists():
        value = read(stamp)
        if value['parent_descriptor_sha256'] != sha256(descriptor) or value['new_id'] != folder.name:
            raise ValueError('Normalization import identity changed')
        return value
    if list((parent / 'results').glob('*.json')) or parent_spec['validation_answers_observed'] != 0:
        raise ValueError('This preprocessing-only repair must precede validation answers')
    if sha256(parent / 'protocol.json') != parent_spec['parent_protocol_sha256']:
        raise ValueError('Original validation protocol changed')
    if any(sha256(parent / name) != expected for name, expected in parent_spec['files'].items()):
        raise ValueError('Stopped parent artifacts changed during normalization repair')
    by_document = {doc['document_id']: doc for doc in documents}
    for kind in ('dense_done', 'graph_done'):
        for path in (parent / kind).glob('*.json'):
            old = read(path)
            if old['text_sha256'] != by_document[old['document_id']]['text_sha256']:
                raise ValueError('A processed passage changed; do not import its vectors or graph')
    chunks = read(parent / 'graph/shared200/kv_store_text_chunks.json')
    if any(key not in sources or row['content'] != sources[key]['text'] for key, row in chunks.items()):
        raise ValueError('Processed graph source identity differs after normalization')
    with closing(sqlite3.connect((parent / 'dense/vectors.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        for document_id, content, vector in db.execute('SELECT document_id,content,vector FROM chunks'):
            array = np.frombuffer(vector, dtype=np.float32)
            if content != by_document[document_id]['text'] or array.shape != (1024,) or not np.isfinite(array).all():
                raise ValueError('Imported dense vectors do not match unchanged canonical passages')
    for name in ('graph', 'dense', 'inference', 'graph_done', 'dense_done'):
        shutil.copytree(parent / name, folder / name, dirs_exist_ok=True)
    if any(sha256(folder / name) != expected for name, expected in parent_spec['files'].items()):
        raise ValueError('Imported prefix copy differs from preserved original')
    original_manifest = read(folder / 'dense/manifest.json')
    write_json(folder / 'import_dense_manifest.original.json', original_manifest)
    new_manifest = {**original_manifest, 'corpus_version': content_hash(documents)}
    write_json(folder / 'dense/manifest.json', new_manifest)
    with closing(sqlite3.connect((folder / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        count = db.execute('SELECT count(*) FROM requests').fetchone()[0]
        states = dict(db.execute('SELECT state,count(*) FROM requests GROUP BY state'))
    value = {'new_id': folder.name, 'parent_id': parent.name, 'parent_descriptor_sha256': sha256(descriptor),
             'copied_files': len(parent_spec['files']), 'copied_request_reservations': count, 'request_states': states,
             'preserved_dense_documents': parent_spec['dense_documents'], 'preserved_graph_documents': parent_spec['graph_documents'],
             'dense_sqlite_sha256_unchanged': sha256(folder / 'dense/vectors.sqlite') == sha256(parent / 'dense/vectors.sqlite'),
             'dense_manifest_change': {'field': 'corpus_version', 'before': original_manifest['corpus_version'], 'after': new_manifest['corpus_version']},
             'vectors_recomputed': 0, 'model_requests': 0, 'candidate_parameters_changed': False, 'imported_at': now()}
    write_json(stamp, value)
    return value
