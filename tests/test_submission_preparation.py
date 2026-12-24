import json
from contextlib import closing
from pathlib import Path
import sqlite3

import pytest

from backend.atomic_io import write_json
from backend.parsing import digest
from scripts.prepare_submission import prepare


def make_submission(root):
    (root / 'data').mkdir()
    (root / '课件').mkdir()
    pdf = root / '课件/lec1 lesson.pdf'
    pdf.write_bytes(b'%PDF-test-source')
    catalog = root / 'data/catalog.sqlite'
    with closing(sqlite3.connect(catalog)) as db, db:
        db.execute('CREATE TABLE documents (id TEXT,name TEXT,path TEXT,sha256 TEXT,removed INT,aliases TEXT)')
        db.execute('INSERT INTO documents VALUES (?,?,?,?,0,?)', ('doc', pdf.name, 'original-machine-path', digest(pdf), '[]'))
    (root / '.env').write_text('MODEL_CALLS_ENABLED=false\n', encoding='utf-8')
    (root / 'README.md').write_text('submission', encoding='utf-8')
    report = root / 'research/bc_round/delivery-verification.json'
    report.parent.mkdir(parents=True)
    report.write_text('{}', encoding='utf-8')
    write_json(root / 'submission-manifest.json', {'graph_id': 'a' * 24,
        'files': {p.relative_to(root).as_posix(): digest(p) for p in (catalog, pdf, root / 'README.md', report)}})
    return catalog, pdf


def test_rebase_verifies_all_files_before_catalog_mutation(tmp_path):
    catalog, _ = make_submission(tmp_path)
    initial = digest(catalog)
    manifest = json.loads((tmp_path / 'submission-manifest.json').read_text('utf-8'))
    write_json(tmp_path / 'submission-manifest.json', {**manifest, 'files': {'../outside': initial}})
    with pytest.raises(ValueError, match='路径无效'):
        prepare(tmp_path)
    assert digest(catalog) == initial
    write_json(tmp_path / 'submission-manifest.json', manifest)
    (tmp_path / 'README.md').write_text('changed', encoding='utf-8')
    with pytest.raises(ValueError, match='校验失败'):
        prepare(tmp_path)
    assert digest(catalog) == initial
    assert not (tmp_path / '.submission-prepared.json').exists()


def test_prepared_submission_survives_directory_move_and_checks_immutable_files(tmp_path):
    root = tmp_path / 'first'
    root.mkdir()
    make_submission(root)
    assert prepare(root)['rebased_documents'] == 1
    (root / 'research/bc_round/delivery-verification.json').write_text('{"verified_again":true}', encoding='utf-8')
    assert prepare(root)['rebased_documents'] == 1
    moved = tmp_path / 'moved'
    root.rename(moved)
    assert prepare(moved)['rebased_documents'] == 1
    with closing(sqlite3.connect(moved / 'data/catalog.sqlite')) as db:
        assert Path(db.execute('SELECT path FROM documents').fetchone()[0]) == moved / '课件/lec1 lesson.pdf'
    (moved / '课件/lec1 lesson.pdf').write_bytes(b'altered')
    with pytest.raises(ValueError, match='校验失败'):
        prepare(moved)
    marker = json.loads((moved / '.submission-prepared.json').read_text('utf-8'))
    assert marker['graph_id'] == 'a' * 24
