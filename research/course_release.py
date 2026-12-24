"""Build and restore a local course bundle without credentials or model weights."""
import json
import shutil
import sqlite3
import zipfile

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from research.course_rounds import frozen
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.paper_protocol import content_hash
from scripts.restore_course_bundle import restore


def release():
    parent, _, _ = frozen()
    target = parent / 'release'
    tag = content_hash([parent.name, now()])[:12]
    staging = ROOT / 'tmp/course-release-stage' / tag
    staging.mkdir(parents=True, exist_ok=True)
    # Source modules are needed by existing local graph adapters as well as the application.
    files = set()
    for base, pattern in (('backend', '*.py'), ('research', '*.py'), ('scripts', '*.ps1'), ('scripts', '*.py'), ('config', '*.json'), ('frontend/dist', '*'), ('课件', '*.pdf'), ('docs', '*.md')):
        files.update(path for path in (ROOT / base).rglob(pattern) if path.is_file() and '__pycache__' not in path.parts and not path.resolve().is_relative_to(target.resolve()))
    data_folders = ('data/course_text/versions', 'data/course_design/indexes', 'data/course_chapters',
                    'data/page_notes', 'data/indexes', 'data/parsed', 'data/ocr_cache',
                    'data/course_text/answers', 'data/course_text/query_inference')
    for base in data_folders:
        files.update(path for path in (ROOT / base).rglob('*') if path.is_file()
                     and path.suffix != '.log' and not path.name.endswith(('-wal', '-shm')))
    for name in ('README.md', 'pyproject.toml', 'requirements.lock.txt', '.env.example', 'data/course_text/active.json', 'research/course_design/index_pointer.json'):
        if (ROOT / name).is_file():
            files.add(ROOT / name)
    chapter_pointer = ROOT / 'research/course_chapter_graph/pointer.json'
    if chapter_pointer.is_file():
        files.add(chapter_pointer)
        ident = json.loads(chapter_pointer.read_text('utf-8'))['id']
        for name in ('preview.json', 'preview-release.json'):
            files.add(chapter_pointer.parent / ident / name)
    files.add(ROOT / 'research/course_rounds/pointer.json')
    for name in ('research/stage4/expansion_plan.json', 'research/completion/local_embedding_spec.json',
                 'research/completion/STOP_LOCAL_WORK', 'data/local_runtime/runtime_spec.json'):
        if (ROOT / name).is_file():
            files.add(ROOT / name)
    for path in parent.rglob('*'):
        if path.is_file() and not path.resolve().is_relative_to(target.resolve()):
            files.add(path)
    for source in files:
        if source.name == '.env' or source.suffix in ('.gguf', '.sqlite', '.db'):
            continue
        dest = staging / source.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
    # Transactionally snapshot SQLite rather than copying live WAL files.
    databases = [ROOT / 'data/catalog.sqlite'] + sorted(path for path in files if path.suffix == '.sqlite')
    for path in databases:
        dest = staging / path.relative_to(ROOT)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if path.name in ('pages.sqlite', 'lexical.sqlite'):
            shutil.copyfile(path, dest)
        else:
            with sqlite3.connect(path.as_uri() + '?mode=ro', uri=True) as source_db, sqlite3.connect(dest) as dest_db:
                source_db.backup(dest_db)
    # Scan every packaged file, including database snapshots and .env.example.
    from dotenv import dotenv_values
    credentials = [value.encode() for key, value in dotenv_values(ROOT / '.env').items() if value and 'KEY' in key and len(value) >= 12]
    for path in staging.rglob('*'):
        if path.is_file():
            data = path.read_bytes()
            if any(value in data for value in credentials):
                raise ValueError('Credential found in bundle input: ' + str(path.relative_to(staging)))
    checksums = {str(p.relative_to(staging)): sha256(p) for p in staging.rglob('*') if p.is_file()}
    manifest = {'at': now(), 'files': checksums, 'model_weights_included': False, 'env_included': False,
                'contains': 'Course PDFs, indexes, code, frontend and local learning history; keep the bundle private.',
                'dependencies': 'Reuse requirements.lock.txt and separately provision verified local model files.'}
    write_json(staging / 'bundle-manifest.json', manifest)
    target.mkdir(parents=True, exist_ok=True)
    archive = target / ('course-bundle-' + tag + '.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=3) as zipped:
        for path in sorted(staging.rglob('*')):
            if path.is_file():
                zipped.write(path, path.relative_to(staging))
    restored = ROOT / 'tmp/course-restore-drill' / tag
    recovered = restore(archive, restored)
    settings = Settings(root=restored, data_dir=restored / 'data')
    # Deliberately disable generation in the restore drill: original-course lookup must remain usable.
    settings.course_demo_enabled = settings.enabled = settings.embed_enabled = settings.kg_embedding_enabled = False
    from backend.course_text_index import CourseTextIndex, index_folder
    active = json.loads((restored / 'data/course_text/active.json').read_text('utf-8'))['id']
    assert CourseTextIndex(index_folder(restored, active)).scope['pages'] == 890
    with TestClient(create_app(settings)) as client:
        result = client.get('/api/search', params={'q': 'Back-off'}).json()
        assert result['results'] and result['scope']['page_count'] == 890
        source = next(row for row in result['results'] if row['page'] == 36)
        image = client.get(f"/api/documents/{source['document_id']}/pages/36/image")
        assert image.status_code == 200
        main = client.get('/api/expanded/graph', params={'limit': 300}).json()
        assert (len(main['nodes']), len(main['edges'])) == (239, 254)
        registry = json.loads((restored / 'data/course_chapters/active.json').read_text('utf-8'))['chapters']
        chapter_counts = {}
        for key, row in registry.items():
            url = f'/api/chapters/{key}/graph?include_noise=true'
            graph = client.get(url).json()
            assert (len(graph['nodes']), len(graph['edges'])) == (row['nodes'], row['edges'])
            chapter_counts[key] = [row['nodes'], row['edges']]
        target_preview = restored / registry['10']['folder'] / 'preview.json'
        approved = target_preview.read_bytes()
        try:
            target_preview.write_text('{}', encoding='utf-8')
            assert client.get('/api/chapters/10/graph').status_code == 409
            assert client.get('/api/chapters/7/graph').status_code == 200
        finally:
            target_preview.write_bytes(approved)
        assert client.get('/api/chapters/10/graph').status_code == 200
    report = {'at': now(), 'archive': str(archive.relative_to(ROOT)), 'archive_sha256': sha256(archive),
              'files_verified': recovered['verified_files'], 'rebased_documents': recovered['rebased_documents'],
              'restore_scope_pages': 890, 'source_image_status': image.status_code,
              'restored_main_graph': [239, 254], 'restored_chapters': chapter_counts,
              'tampered_chapter_rejected_and_recovered': True,
              'env_included': False, 'model_weights_included': False,
              'drill': 'Isolated-directory restore with existing Python environment; no claim of clean-OS install.'}
    write_json(target / 'restore-results.json', report)
    return report


if __name__ == '__main__':
    print(json.dumps(release(), ensure_ascii=False))
