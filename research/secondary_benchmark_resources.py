"""Acquire the official 2Wiki release and scorer without opening test rows."""

import argparse
import json
import zipfile
from pathlib import Path

import httpx

from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json

REVISION = '13800e5be57df1b4040b9b1588c6c811779e69e9'
REPOSITORY = 'https://github.com/Alab-NII/2wikimultihop'
ARCHIVE_URL = 'https://dl.dropboxusercontent.com/s/ms2m13252h6xubs/data_ids_april7.zip?dl=1'
UPSTREAM_FILES = ('README.md', 'LICENSE', '2wikimultihop_evaluate.py', '2wikimultihop_evaluate_v1.1.py')
ARCHIVE_LIMIT = 512 * 1024 * 1024


def archive_members(path):
    """Read only the ZIP directory; preserve every unparsed data split."""
    with zipfile.ZipFile(path) as archive:
        rows = [{'name': item.filename, 'bytes': item.file_size, 'compressed_bytes': item.compress_size,
                 'crc32': f'{item.CRC:08x}'} for item in archive.infolist() if not item.is_dir()]
    names = [Path(row['name']).name for row in rows]
    if not {'dev.json', 'id_aliases.json'}.issubset(names):
        raise ValueError('The official alias-aware release lacks development data or aliases')
    if any(Path(name).is_absolute() or '..' in Path(name).parts for name in (r['name'] for r in rows)):
        raise ValueError('Unexpected archive member path')
    return rows


def acquire(root=ROOT):
    root = Path(root)
    folder = root / 'data/reproduction_local/secondary_benchmark/2wiki-resources'
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / 'resources.json'
    if target.exists():
        value = json.loads(target.read_text('utf-8'))
        if any(sha256(folder / name) != expected for name, expected in value['files'].items()):
            raise ValueError('Previously acquired 2Wiki resources changed')
        return value
    with httpx.Client(timeout=httpx.Timeout(60, read=120), follow_redirects=True) as client:
        for name in UPSTREAM_FILES:
            path = folder / name
            if not path.exists():
                response = client.get(f'https://raw.githubusercontent.com/Alab-NII/2wikimultihop/{REVISION}/{name}')
                response.raise_for_status()
                path.write_bytes(response.content)
        archive = folder / 'data_ids_april7.zip'
        if not archive.exists():
            partial = archive.with_suffix('.zip.part')
            if partial.exists():
                # A failed public download has no inference cost. Keep its bytes
                # and start a separate transport attempt; never treat it as data.
                partial.rename(folder / ('incomplete-' + content_hash([now(), partial.stat().st_size])[:16] + '.part'))
            size = 0
            with client.stream('GET', ARCHIVE_URL) as response:
                response.raise_for_status()
                if response.status_code != 200 or response.headers.get('content-range'):
                    raise ValueError('Refuse a cached partial ZIP response')
                with partial.open('xb') as output:
                    for block in response.iter_bytes(1024 * 1024):
                        if size == 0 and block[:4] != b'PK\x03\x04':
                            raise ValueError('The official download did not return a ZIP archive')
                        size += len(block)
                        if size > ARCHIVE_LIMIT:
                            raise ValueError('Official archive exceeds the512MiB resource limit')
                        output.write(block)
                        if size % (16 * 1024 * 1024) == 0:
                            print(json.dumps({'downloaded_bytes': size, 'paid_api_requests': 0}), flush=True)
            archive_members(partial)
            partial.rename(archive)
    value = {'repository': REPOSITORY, 'revision': REVISION, 'official_readme_data_link': ARCHIVE_URL,
             'release': '2021-04-07 sentence-segmentation correction with alias-aware evaluation',
             'files': {name: sha256(folder / name) for name in (*UPSTREAM_FILES, 'data_ids_april7.zip')},
             'archive_members': archive_members(archive), 'downloaded_at': now(),
             'code_sha256': sha256(Path(__file__)), 'model_requests': 0, 'paid_api_requests': 0,
             'dataset_rows_parsed': 0, 'external_cohort_selected': False,
             'license_source': 'LICENSE from the pinned original repository',
             'test_labels_public': False, 'future_evaluation_split': 'official labelled dev, never call it hidden test',
             'next_gate': 'freeze the selected algorithm, then independently select200 source-disjoint development rows; retain publisher aliases and original evidence labels',
             'integrity_scope': 'computed acquisition SHA256; publisher archive checksum not supplied'}
    write_json(target, value)
    write_json(root / 'research/completion/secondary_benchmark_resources.json',
               {**value, 'folder': folder.relative_to(root).as_posix(), 'resource_manifest_sha256': sha256(target)})
    return value


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    result = acquire()
    print(json.dumps({key: result[key] for key in ('repository', 'revision', 'archive_members', 'dataset_rows_parsed', 'model_requests')}, ensure_ascii=False))
