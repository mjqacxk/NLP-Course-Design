from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from backend.parsing import digest
from backend.store import Store
from research.reproduction_io import write_json


def test_chapter_preview_has_distinct_scope_and_rejects_changed_source(tmp_path, monkeypatch):
    monkeypatch.setenv('COURSE_DEMO_ENABLED', 'true')
    monkeypatch.setenv('MODEL_CALLS_ENABLED', 'false')
    settings = Settings(root=tmp_path, data_dir=tmp_path / 'data')
    store = Store(settings.data_dir)
    store.execute("INSERT INTO documents(id,name,sha256,status,page_count) VALUES ('doc','test.pdf','hash','parsed',8)")
    ident = 'a' * 24
    root = tmp_path / 'research/course_chapter_graph'
    target = root / ident
    source = {'document_id': 'doc', 'page_start': 7, 'page_end': 7, 'url': '/api/documents/doc/file#page=7'}
    path = target / 'preview.json'
    write_json(root / 'pointer.json', {'id': ident})
    write_json(path, {'index_id': ident, 'total_nodes': 3, 'total_edges': 1,
                      'nodes': [{'id': name, 'sources': [source]} for name in ('Graph', 'Node', 'Unrelated')],
                      'edges': [{'source': 'Graph', 'target': 'Node', 'sources': [source]}]})
    write_json(target / 'preview-release.json', {'id': ident, 'pages': 4, 'nodes': 3, 'edges': 1,
               'preview_sha256': digest(path), 'documents': {'doc': 'hash'}})
    with TestClient(create_app(settings)) as client:
        status = client.get('/api/models/status').json()
        assert status['index']['pages'] == 40 and status['chapter_graph']['pages'] == 4
        graph = client.get('/api/chapter/graph?label=Graph').json()
        assert [node['id'] for node in graph['nodes']] == ['Graph', 'Node']
        assert graph['edges'][0]['sources'][0]['page_start'] == 7
        store.execute("UPDATE documents SET sha256='changed' WHERE id='doc'")
        assert client.get('/api/chapter/graph').status_code == 409
        assert 'chapter_graph' not in client.get('/api/models/status').json()
        store.execute("UPDATE documents SET sha256='hash' WHERE id='doc'")
        write_json(path, {'unexpected': 'data'})
        assert client.get('/api/chapter/graph').status_code == 409
