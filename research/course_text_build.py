"""Build, resume, verify and publish a versioned text-only local course index."""

import argparse
import json
import sqlite3
from contextlib import closing

import httpx
import numpy as np

from backend.course_text_index import ALIAS, DIMENSION, FORMAT, CourseTextIndex, index_folder, read_json, root_folder
from backend.parsing import digest
from backend.text_baseline import tokens
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT
from research.reproduction_io import now, write_json

BATCH = 4


def snapshot():
    catalog = (ROOT / 'data/catalog.sqlite').resolve().as_uri() + '?mode=ro'
    with closing(sqlite3.connect(catalog, uri=True)) as db:
        db.row_factory = sqlite3.Row
        documents = db.execute("SELECT id,name,path,sha256,page_count FROM documents WHERE removed=0 AND status='parsed' ORDER BY id").fetchall()
        rows = db.execute("""SELECT p.document_id,p.page,p.title,p.text,p.metadata,d.name,d.sha256
            FROM pages p JOIN documents d ON d.id=p.document_id
            WHERE d.removed=0 AND d.status='parsed' ORDER BY p.document_id,p.page""").fetchall()
    counts = {}
    for row in rows:
        counts.setdefault(row['document_id'], []).append(row['page'])
    for doc in documents:
        if (counts.get(doc['id'], []) != list(range(1, doc['page_count'] + 1))
                or digest(ROOT / doc['path']) != doc['sha256']):
            raise ValueError('PDF 版本或物理页清单不一致：' + doc['name'])
    sources = []
    excluded = []
    for row in rows:
        doc, page, text = row['document_id'], row['page'], row['text'].strip()
        if not tokens(text):
            excluded.append({'document_id': doc, 'page': page, 'name': row['name'], 'reason': 'no_searchable_ocr'})
            continue
        sources.append({'chunk_id': f'{doc}-p{page}', 'document_id': doc, 'page_start': page, 'page_end': page,
                        'name': row['name'], 'title': row['title'], 'text': text, 'document_sha256': row['sha256'],
                        'printed_slide': json.loads(row['metadata']).get('printed_slide_number'),
                        'url': f'/api/documents/{doc}/file#page={page}'})
    return sources, excluded


def prepare():
    sources, excluded = snapshot()
    if not sources:
        raise ValueError('No eligible course OCR')
    spec = {'format': FORMAT, 'source_sha256': content_hash(sources), 'pages': len(sources),
            'documents': len({s['document_id'] for s in sources}), 'excluded': excluded,
            'embedding': read_json(ROOT / 'research/completion/local_embedding_spec.json'), 'alias': ALIAS,
            'batch': BATCH, 'caps': {'requests': (len(sources) + BATCH - 1) // BATCH,
                                    'input_tokens': 8192 * ((len(sources) + BATCH - 1) // BATCH), 'output_tokens': 0},
            'paid_api_request_cap': 0}
    ident = content_hash(spec)[:24]
    target = index_folder(ROOT, ident)
    if not (target / 'protocol.json').exists():
        write_json(target / 'sources.json', sources)
        write_json(target / 'protocol.json', {'spec': spec, 'frozen_at': now()})
    write_json(root_folder(ROOT) / 'prepared.json', {'id': ident})
    return target


def build(target, max_batches=None):
    spec = read_json(target / 'protocol.json')['spec']
    sources = read_json(target / 'sources.json')
    if content_hash(spec)[:24] != target.name or content_hash(sources) != spec['source_sha256']:
        raise ValueError('Frozen course snapshot changed')
    if (target / 'ready.json').exists():
        return CourseTextIndex(target).scope
    model_path = ROOT / 'data/local_runtime/embedding' / spec['embedding']['filename']
    props = httpx.get('http://127.0.0.1:8779/props', trust_env=False, timeout=4)
    props.raise_for_status()
    if (props.json()['model_alias'] != ALIAS or (ROOT / props.json()['model_path']).resolve() != model_path.resolve()
            or digest(model_path) != spec['embedding']['sha256']):
        raise ValueError('BGE-M3 service differs from the frozen embedding configuration')
    model = LocalModelSession(target / 'build_inference', caps=spec['caps'])
    path = target / 'pages.sqlite'
    with closing(sqlite3.connect(path)) as db:
        db.execute('CREATE TABLE IF NOT EXISTS pages(ordinal INTEGER PRIMARY KEY, source TEXT NOT NULL, vector BLOB NOT NULL)')
        present = {ordinal for (ordinal,) in db.execute('SELECT ordinal FROM pages')}
        used_batches = 0
        for start in range(0, len(sources), BATCH):
            batch = sources[start:start + BATCH]
            ordinals = set(range(start, start + len(batch)))
            if ordinals <= present:
                continue
            if ordinals & present:
                raise ValueError('Checkpoint contains a partial transaction')
            if max_batches is not None and used_batches >= max_batches:
                break
            vectors = model.embed_sync([source['text'] for source in batch])
            with db:
                db.executemany('INSERT INTO pages VALUES (?,?,?)', [
                    (start + offset, json.dumps(source, ensure_ascii=False), np.asarray(vector, dtype='<f4').tobytes())
                    for offset, (source, vector) in enumerate(zip(batch, vectors, strict=True))])
            present.update(ordinals)
            used_batches += 1
            if used_batches == 1 or used_batches % 20 == 0 or len(present) == len(sources):
                print(f'Checkpoint {len(present)}/{len(sources)} pages', flush=True)
        if db.execute('PRAGMA quick_check').fetchone() != ('ok',):
            raise ValueError('Index storage failed SQLite integrity check')
    state = {'id': target.name, 'pages': len(present), 'planned': len(sources), 'usage': model.stats()}
    if present != set(range(len(sources))):
        return {**state, 'state': 'checkpoint'}
    write_json(target / 'ready.json', {**state, 'format': FORMAT, 'dimension': DIMENSION,
                                     'documents': spec['documents'], 'database_sha256': digest(path), 'completed_at': now()})
    return {**state, 'state': 'built'}


def verify(target):
    index = CourseTextIndex(target)
    current, excluded = snapshot()
    protocol = read_json(target / 'protocol.json')['spec']
    if (content_hash(protocol)[:24] != target.name or content_hash(index.sources) != protocol['source_sha256']
            or len(index.sources) != protocol['pages'] or not np.allclose(np.linalg.norm(index.vectors, axis=1), 1, atol=1e-5)):
        raise ValueError('Vector or source mismatch')
    current_rows = {row['chunk_id']: row for row in current}
    if any(current_rows.get(row['chunk_id']) != row for row in index.sources):
        raise ValueError('Some PDF or OCR sources changed since indexing')
    # A previous complete subset may be restored after new course pages are added.
    return {**index.scope, 'current_ocr_pages': len(current), 'excluded': excluded, 'source_mapping_verified': True}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'build', 'verify', 'activate', 'fallback'))
    parser.add_argument('--version')
    parser.add_argument('--max-batches', type=int)
    args = parser.parse_args()
    if args.command == 'prepare':
        print(prepare())
    elif args.command == 'fallback':
        write_json(root_folder(ROOT) / 'active.json', {'id': None, 'published_at': now()})
        print('Local semantic search restored to the original pilot scope.')
    else:
        ident = args.version or read_json(root_folder(ROOT) / 'prepared.json')['id']
        target = index_folder(ROOT, ident)
        if args.command == 'build':
            result = build(target, args.max_batches)
        else:
            result = verify(target)
            if args.command == 'activate':
                write_json(root_folder(ROOT) / 'active.json', {'id': ident, 'published_at': now()})
        print(json.dumps(result, ensure_ascii=False))
