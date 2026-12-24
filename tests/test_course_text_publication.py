import json
import sqlite3
from contextlib import closing

import numpy as np
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.course_text_index import DIMENSION, FORMAT, CourseTextService, index_folder, root_folder
from backend.main import create_app
from backend.parsing import digest
from research.local_reproduction_client_v2 import LocalModelSession
from research.reproduction_io import write_json


def test_published_text_scope_preserves_graph_and_switches_versions(tmp_path, monkeypatch):
    monkeypatch.setenv('COURSE_DEMO_ENABLED', 'true')
    monkeypatch.setenv('MODEL_CALLS_ENABLED', 'false')
    monkeypatch.setattr(CourseTextService, '_online', lambda self: True)
    monkeypatch.setattr(LocalModelSession, 'embed_sync', lambda self, texts: np.eye(len(texts), DIMENSION, dtype=np.float32))
    settings = Settings(root=tmp_path, data_dir=tmp_path / 'data')
    app = create_app(settings)
    pointer = root_folder(tmp_path) / 'active.json'
    original_pdf = tmp_path / 'test.pdf'
    original_pdf.write_bytes(b'%PDF-1.7 source fixture')
    source_hash = digest(original_pdf)
    with closing(sqlite3.connect(settings.data_dir / 'catalog.sqlite')) as db, db:
        db.execute("INSERT INTO documents(id,name,path,sha256,status,page_count) VALUES ('doc','test.pdf',?,?,'parsed',8)",
                   (str(original_pdf), source_hash))
    for ident, page in (('a' * 24, 3), ('b' * 24, 7)):
        version = index_folder(tmp_path, ident)
        version.mkdir(parents=True)
        file = version / 'pages.sqlite'
        source = {'chunk_id': f'doc-p{page}', 'document_id': 'doc', 'document_sha256': source_hash,
                  'name': 'test.pdf', 'title': 'test', 'text': 'test', 'page_start': page, 'page_end': page,
                  'url': f'/api/documents/doc/file#page={page}'}
        with closing(sqlite3.connect(file)) as db, db:
            db.execute("CREATE TABLE pages(ordinal INTEGER PRIMARY KEY,source TEXT,vector BLOB)")
            db.execute("INSERT INTO pages VALUES(0,?,?)",
                       (json.dumps(source), np.eye(1, DIMENSION, dtype='<f4').tobytes()))
        write_json(version / 'ready.json', {'id': ident, 'format': FORMAT, 'dimension': DIMENSION,
                                           'database_sha256': digest(file), 'pages': 1, 'documents': 1})
    with TestClient(app) as client:
        for ident, page in (('a' * 24, 3), ('b' * 24, 7), ('a' * 24, 3)):
            write_json(pointer, {'id': ident})
            status = client.get('/api/models/status').json()
            assert status['index']['pages'] == 40
            assert status['services']['semantic']['index']['id'] == ident
            response = client.post('/api/semantic/search', json={'query': 'test'})
            assert response.json()['results'][0]['page_start'] == page
        response = client.post('/api/chat', json={'question': 'test', 'retrieval': 'semantic'})
        assert 'event: done' in response.text and '/file#page=3' in response.text
        pair = client.post('/api/chat', json={'question': '（1）比较这两个概念。\n（2）给出应用实例？', 'retrieval': 'semantic'})
        assert 'local_bge_m3_split_top4' in pair.text and 'event: done' in pair.text
        with closing(sqlite3.connect(settings.data_dir / 'catalog.sqlite')) as db, db:
            db.execute("UPDATE documents SET removed=1 WHERE id='doc'")
        assert client.post('/api/semantic/search', json={'query': 'test'}).json()['results'] == []
        write_json(pointer, {'id': '../invalid'})
        assert client.post('/api/semantic/search', json={'query': 'test'}).status_code == 503
        write_json(pointer, {'id': None})
        assert client.get('/api/models/status').json()['services']['semantic']['index']['pages'] == 40
