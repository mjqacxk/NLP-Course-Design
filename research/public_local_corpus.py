"""Freeze full four-domain original text and comparable token chunks for local runs."""

import argparse
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import tiktoken

from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, prepared_folder, sha256, verify_prepared
from research.reproduction_io import now, write_json


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def prepare(root=ROOT):
    from lightrag.utils import sanitize_text_for_encoding
    prepared, info = prepared_folder(root)
    verify_prepared(prepared)
    source = read(prepared / 'manifest.json')
    spec = {'corpus_version': source['id'], 'corpus_manifest_sha256': sha256(prepared / 'manifest.json'),
            'tokenizer': 'cl100k_base', 'chunk_tokens': 1200, 'overlap_tokens': 100,
            'normalization': 'Official sanitize_text_for_encoding after token-window decoding',
            'code_sha256': sha256(Path(__file__)), 'official_queries_included': False,
            'original_document_bytes_preserved': True}
    ident = content_hash(spec)[:24]
    folder = Path(root) / 'data/reproduction_local/corpora' / ident
    if (folder / 'manifest.json').exists():
        manifest = read(folder / 'manifest.json')
        if manifest['spec'] != spec or sha256(folder / 'chunks.sqlite') != manifest['chunks_sqlite_sha256']:
            raise ValueError('Frozen local corpus inputs changed')
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    database = folder / 'chunks.build.sqlite'
    if database.exists():
        raise ValueError('Unfinished local corpus preparation retained; reconcile before rebuilding')
    encoder = tiktoken.get_encoding(spec['tokenizer'])
    documents = []
    with closing(sqlite3.connect(database)) as db:
        db.executescript('CREATE TABLE documents(id TEXT PRIMARY KEY,domain TEXT,path TEXT,sha256 TEXT,tokens INTEGER);'
                         'CREATE TABLE chunks(id TEXT PRIMARY KEY,document_id TEXT,start_token INTEGER,end_token INTEGER,content TEXT,content_sha256 TEXT);')
        for domain in source['domains']:
            count = 0
            for document in domain['documents']:
                path = prepared / document['path']
                if sha256(path) != document['sha256']:
                    raise ValueError('Original public text differs')
                text = path.read_text('utf-8')
                tokens = encoder.encode(text, disallowed_special=())
                row = {'id': document['id'], 'domain': domain['domain'], 'path': path.relative_to(root).as_posix(),
                       'sha256': document['sha256'], 'tokens': len(tokens)}
                db.execute('INSERT INTO documents VALUES (?,?,?,?,?)', tuple(row.values()))
                chunks = []
                for start in range(0, len(tokens), 1100):
                    end = min(start + 1200, len(tokens))
                    content = sanitize_text_for_encoding(encoder.decode(tokens[start:end]))
                    key = content_hash([document['id'], start, end, content])[:32]
                    chunks.append((key, document['id'], start, end, content, content_hash(content)))
                    if end == len(tokens):
                        break
                db.executemany('INSERT INTO chunks VALUES (?,?,?,?,?,?)', chunks)
                documents.append({**row, 'chunks': len(chunks)})
                count += len(chunks)
            db.commit()
            print(json.dumps({'domain': domain['domain'], 'chunks': count}), flush=True)
    database.rename(folder / 'chunks.sqlite')
    manifest = {'id': ident, 'spec': spec, 'created_at': now(), 'documents': documents,
                'domains': {domain: {'documents': len(items := [row for row in documents if row['domain'] == domain]),
                                    'tokens': sum(row['tokens'] for row in items), 'chunks': sum(row['chunks'] for row in items)}
                            for domain in ('agriculture', 'cs', 'legal', 'mix')},
                'chunks_sqlite_sha256': sha256(folder / 'chunks.sqlite'), 'paid_api_requests': 0}
    write_json(folder / 'manifest.json', manifest)
    write_json(Path(root) / 'research/completion/full_corpus_pointer.json', {'id': ident, 'folder': folder.relative_to(root).as_posix(),
                                                                          'manifest_sha256': sha256(folder / 'manifest.json')})
    return folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    folder = prepare()
    print(json.dumps({'corpus': str(folder), 'summary': read(folder / 'manifest.json')['domains'], 'model_requests': 0}))


if __name__ == '__main__':
    main()
