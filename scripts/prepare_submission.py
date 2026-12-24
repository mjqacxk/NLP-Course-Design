"""Verify a fresh submission and rebase only its local course catalog."""
import argparse
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path, PurePosixPath
import sqlite3
import stat

from backend.atomic_io import write_json
from backend.parsing import digest
from scripts.restore_course_bundle import restore_graph_profile

MUTABLE_OUTPUTS = {'data/catalog.sqlite', 'research/bc_round/delivery-verification.json',
                   'data/acceptance/full-course-graph/live-verification.json',
                   'data/acceptance/full-course-graph/offline-junit.xml',
                   'data/acceptance/full-course-graph/submission-tests.xml'}


def checked_file(root, name, directories):
    """Check each parent once; Windows Path.resolve per member is very costly."""
    parts = PurePosixPath(name)
    if not parts.parts or parts.is_absolute() or '..' in parts.parts or '\\' in name or ':' in name:
        raise ValueError('提交文件路径无效：' + name)
    path = root.joinpath(*parts.parts)
    unseen, parent = [], path.parent
    while parent not in directories:
        unseen.append(parent)
        parent = parent.parent
    for directory in reversed(unseen):
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError('提交目录不能包含链接或重解析点：' + name)
        directories.add(directory)
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise ValueError('提交文件缺失或为链接：' + name)
    return path


def prepare(root):
    root = Path(root).resolve()
    manifest_path = root / 'submission-manifest.json'
    manifest = json.loads(manifest_path.read_text('utf-8'))
    marker = root / '.submission-prepared.json'
    prior = json.loads(marker.read_text('utf-8')) if marker.exists() else None
    if prior and prior['manifest_sha256'] != digest(manifest_path):
        raise ValueError('提交清单已变化，请使用新目录重新解压。')
    directories, checks = {root}, []
    for name, sha in manifest['files'].items():
        path = checked_file(root, name, directories)
        if name in MUTABLE_OUTPUTS and prior:
            continue  # Local history and freshly recomputed reports may change after first verification.
        checks.append((name, path, sha))
    def verify_file(row):
        name, path, sha = row
        if digest(path) != sha:
            raise ValueError('提交文件校验失败：' + name)
    # Independent, read-only hashing; all checks must finish before any rebasing.
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(verify_file, checks))
    with closing(sqlite3.connect(root / 'data/catalog.sqlite')) as db, db:
        rows = db.execute('SELECT id,name,sha256 FROM documents WHERE removed=0').fetchall()
        updates = []
        for ident, name, sha in rows:
            path = (root / '课件' / name).resolve()
            if not path.is_relative_to(root / '课件') or not path.is_file() or digest(path) != sha:
                raise ValueError('课件已改变或缺失：' + name)
            updates.append((str(path), ident))
        db.executemany('UPDATE documents SET path=?,aliases=\'[]\' WHERE id=?', updates)
    if not (root / '.env').exists():
        restore_graph_profile(root)
    result = {'manifest_sha256': digest(manifest_path), 'graph_id': manifest['graph_id'],
              'verified_files': len(manifest['files']), 'rebased_documents': len(rows),
              'mutable_files': sorted(MUTABLE_OUTPUTS | {'.env'})}
    write_json(marker, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(prepare(args.root), ensure_ascii=False))
