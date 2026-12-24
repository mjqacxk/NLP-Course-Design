import json

import pymupdf
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from backend.parsing import digest
from backend.round_status import rounds_router
from backend.store import Store


def test_latest_course_catalog_is_separate_and_hash_checked(tmp_path):
    app = FastAPI()
    app.include_router(rounds_router(tmp_path))
    old_id, expansion_id, release_id = 'a' * 24, 'b' * 24, 'c' * 24
    old_root = tmp_path / 'research/course_rounds'
    (old_root / old_id).mkdir(parents=True)
    (old_root / 'pointer.json').write_text(json.dumps({'id': old_id}))
    expansion = tmp_path / 'research/course_benchmark_expansion'
    release = expansion / expansion_id / 'extension' / release_id
    with TestClient(app) as client:
        assert client.get('/api/course-rounds/status').json()['latest_catalog'] is None
        assert client.get('/api/course-rounds/dataset/latest').status_code == 404
        release.mkdir(parents=True)
        (expansion / 'pointer.json').write_text(json.dumps({'id': expansion_id}))
        dataset = release / 'expanded-course-silver.json'
        questions = [{'id': 'sample', 'human_gold': False}]
        dataset.write_text(json.dumps(questions))
        manifest = release / 'manifest.json'
        manifest.write_text(json.dumps({
            'id': release_id, 'n': 1, 'holdout': 1, 'all_types': {'definition': 1},
            'files_sha256': {dataset.name: digest(dataset)},
        }))
        (expansion / expansion_id / 'extension-pointer.json').write_text(json.dumps({
            'id': release_id, 'manifest_sha256': digest(manifest),
        }))
        assert client.get('/api/course-rounds/status').json()['latest_catalog']['n'] == 1
        assert client.get('/api/course-rounds/dataset/latest').json()['questions'] == questions
        dataset.write_text('[]')
        assert client.get('/api/course-rounds/dataset/latest').status_code == 409
        manifest.write_text('{}')
        assert client.get('/api/course-rounds/dataset/latest').status_code == 409


def test_chapter_release_is_read_only_and_rejects_tampering(tmp_path):
    settings = Settings(root=tmp_path, data_dir=tmp_path / 'data')
    path = tmp_path / 'fixture.pdf'
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(path)
    store = Store(settings.data_dir)
    doc = store.register(path)
    store.execute("UPDATE documents SET status='parsed' WHERE id=?", (doc['id'],))
    target = tmp_path / 'research/course_rounds' / ('a' * 24) / 'chapters/7'
    target.mkdir(parents=True)
    preview = {'nodes': [{'id': 'A'}, {'id': 'B'}], 'edges': [{'source': 'A', 'target': 'B'}], 'total_nodes': 2, 'total_edges': 1}
    (target / 'preview.json').write_text(json.dumps(preview), encoding='utf-8')
    registry = tmp_path / 'data/course_chapters/active.json'
    registry.parent.mkdir(parents=True)
    registry.write_text(json.dumps({'chapters': {'7': {'title': 'fixture', 'id': 'fixture', 'pages': 1, 'nodes': 2, 'edges': 1,
        'folder': str(target.relative_to(tmp_path)), 'preview_sha256': digest(target / 'preview.json'), 'documents': {doc['id']: doc['sha256']}}}}), encoding='utf-8')
    with TestClient(create_app(settings)) as client:
        assert client.get('/api/chapters').json()[0]['pages'] == 1
        assert len(client.get('/api/chapters/7/graph?label=A').json()['nodes']) == 2
        (target / 'preview.json').write_text('{}', encoding='utf-8')
        assert client.get('/api/chapters/7/graph').status_code == 409


def test_visual_note_is_separate_from_ocr_and_version_bound(tmp_path):
    settings = Settings(root=tmp_path, data_dir=tmp_path / 'data')
    path = tmp_path / 'fixture.pdf'
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.save(path)
    store = Store(settings.data_dir)
    doc = store.register(path)
    store.execute('UPDATE documents SET page_count=1 WHERE id=?', (doc['id'],))
    folder = tmp_path / 'data/page_notes'
    folder.mkdir()
    note = folder / (doc['id'] + '-1.json')
    note.write_text(json.dumps({'document_sha256': doc['sha256'], 'text': '[FIXTURE] equation', 'review_kind': 'agent_visual_review'}), encoding='utf-8')
    with TestClient(create_app(settings)) as client:
        image = client.get(f"/api/documents/{doc['id']}/pages/1/image")
        assert image.status_code == 200 and image.headers['etag']
        assert image.headers['cache-control'] == 'private, max-age=0, must-revalidate'
        assert client.get(f"/api/documents/{doc['id']}/pages/1/image", headers={'If-None-Match': image.headers['etag']}).status_code == 304
        assert client.get(f"/api/documents/{doc['id']}/pages/1/visual-note").json()['review_kind'] == 'agent_visual_review'
        assert client.get(f"/api/documents/{doc['id']}/pages/2/visual-note").json() == {'available': False}
        note.write_text(json.dumps({'document_sha256': '0' * 64}), encoding='utf-8')
        assert client.get(f"/api/documents/{doc['id']}/pages/1/visual-note").status_code == 409
