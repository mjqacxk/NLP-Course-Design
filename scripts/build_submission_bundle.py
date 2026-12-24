"""Package source, frozen evidence, original slides and the current graph; omit private state."""
import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import zipfile

from backend.atomic_io import write_json
from backend.course_graph import CourseGraphService
from backend.parsing import digest
from backend.store import Store, now


def build(root, output):
    root, output = root.resolve(), output.resolve()
    target, ready, _, _ = CourseGraphService(root, Store(root / 'data')).load()
    live = json.loads((root / 'data/acceptance/full-course-graph/live-verification.json').read_text('utf-8'))
    if not live['passed'] or live['graph_id'] != ready['id']:
        raise ValueError('Current graph HTTP acceptance must pass before packaging.')
    files = {}
    ignored_parts = {'__pycache__', 'node_modules', '.git', '.pytest_cache', '.ruff_cache', 'query_runtime_v2',
                     'query_inference', 'answer_quality_runtime'}
    def walk(base, excluded=()):
        for current, directories, names in os.walk(base):
            directories[:] = [d for d in directories if d not in ignored_parts and d not in excluded
                and Path(current) / d != root / 'research/sources']
            for name in names:
                yield Path(current) / name
    def add(path, name=None):
        name = name or path.relative_to(root).as_posix()
        if name in {'data/acceptance/full-course-graph/credential-scan.json',
                    'data/acceptance/full-course-graph/submission-verification.json',
                    'data/acceptance/full-course-graph/staged-graph-http.json'}:
            return  # Archive-specific verification lives beside the archive, without self-reference.
        if not path.is_file() or any(part in ignored_parts for part in path.parts):
            return
        if path.suffix in {'.log', '.pyc', '.pyo', '.tsbuildinfo'} or path.name.endswith(('.sqlite-wal', '.sqlite-shm')):
            return
        if path.name == '.env' or path.suffix.lower() in {'.gguf', '.exe', '.dll'}:
            raise ValueError('Unexpected private/runtime file: ' + name)
        files[name] = path
    for folder in ('backend', 'scripts', 'tests', 'config', 'docs', 'frontend', 'research', 'data/indexes',
                   'data/course_design', 'data/course_chapters', 'data/parsed', 'data/ocr_cache', 'data/tokenizers',
                   'data/acceptance/full-course-graph', 'data/course_numeric_lab', 'data/page_notes', 'data/semantic_indexes'):
        for path in walk(root / folder):
            if path.is_relative_to(root / 'research/sources'):
                continue
            add(path)
    # The research UI checks frozen protocol/results from these directories.
    # Public corpus downloads, archived runtime copies and public vector indexes
    # are reproducible inputs, rather than dependencies of read-only review.
    excluded_evidence_parts = {'corpora', 'public_indexes', 'secondary_benchmark', 'interruption_archives',
                               'runtime_profile_replays', 'report_snapshots', 'graph', 'indexes'}
    for folder in ('data/reproduction_local', 'data/local_research', 'data/research_live_pilots',
                   'data/evidence_selection', 'data/hotpot_model_pilots', 'data/graph_context_studies',
                   'data/chronology_studies', 'data/reader_confirmations', 'data/large_local_studies'):
        base = root / folder
        for path in walk(base, excluded_evidence_parts):
            if any(part in excluded_evidence_parts for part in path.relative_to(base).parts):
                continue
            if path.suffix in {'.npy', '.npz', '.bin'} or path.name.startswith('vdb_'):
                continue
            add(path)
    text_id = json.loads((root / 'data/course_text/active.json').read_text('utf-8'))['id']
    for folder in (root / 'data/course_text/versions' / text_id, target,
                   root / ready['build_workspace']):
        for path in walk(folder):
            add(path)
    for name in ('README.md', 'SUBMISSION_README.md', 'pyproject.toml', 'requirements.lock.txt', '.env.example',
                 '.gitignore', 'data/course_text/active.json', 'data/course_graph/active.json',
                 'output/pdf/NLP课程设计报告_BC整合版.pdf'):
        if not (root / name).is_file():
            raise ValueError('Required delivery file missing: ' + name)
        add(root / name)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='submission-', dir=root / 'tmp') as staging:
        stage = Path(staging)
        catalog = stage / 'catalog.sqlite'
        with closing(sqlite3.connect(root / 'data/catalog.sqlite')) as original, closing(sqlite3.connect(catalog)) as copy:
            original.backup(copy)
            for table in ('conversations', 'messages', 'chat_runs', 'learning_bookmarks'):
                if copy.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
                    copy.execute('DELETE FROM ' + table)
            copy.execute("UPDATE documents SET path=name,aliases='[]'")
            copy.commit()
            copy.execute('VACUUM')
            for name, source in copy.execute('SELECT name,path FROM documents WHERE removed=0'):
                doc = next(d for d in Store(root / 'data').rows('SELECT * FROM documents WHERE removed=0') if d['name'] == name)
                add(Path(doc['path']), '课件/' + name)
        files['data/catalog.sqlite'] = catalog
        manifest = {'version': 'BC-full-course-submission-v1', 'at': now(), 'graph_id': ready['id'],
            'files': {name: digest(path) for name, path in sorted(files.items())},
            'scope': 'source, production frontend, course slides, frozen research evidence, graph and acceptance',
            'excludes': ['API credentials', 'personal conversations and bookmarks', 'model weights', 'virtual environments', 'node_modules', 'public benchmark source corpora'],
            'local_models': 'See docs/SUBMISSION_MODELS.md; offline review does not need weights.'}
        write_json(stage / 'submission-manifest.json', manifest)
        temporary = output.with_suffix('.zip.partial')
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name, path in sorted(files.items()):
                archive.write(path, name)
            archive.write(stage / 'submission-manifest.json', 'submission-manifest.json')
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip() is not None:
                raise ValueError('Archive CRC verification failed.')
        temporary.replace(output)
    result = {'path': output.relative_to(root).as_posix(), 'files': len(files), 'bytes': output.stat().st_size,
              'sha256': digest(output), 'graph_id': ready['id'], 'at': now()}
    write_json(output.with_suffix('.manifest.json'), result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('output/submission/NLP课程设计_BC_全课图谱提交包.zip'))
    args = parser.parse_args()
    print(json.dumps(build(Path(__file__).resolve().parents[1], args.output), ensure_ascii=False))
