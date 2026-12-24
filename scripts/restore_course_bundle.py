"""Verify and extract a private course backup into an empty directory."""

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from zipfile import ZipFile


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def restore_graph_profile(destination):
    # Provider identity is part of the old index ID even for read-only browsing.
    pointer = json.loads((destination / 'research/course_design/index_pointer.json').read_text('utf-8'))
    local = destination / pointer['folder'] / 'protocol.json'
    parent_id = json.loads(local.read_text('utf-8'))['spec']['parent_index']
    profile = json.loads((destination / 'data/indexes' / parent_id / 'manifest.json').read_text('utf-8'))
    llm = profile['llm_spec']
    embed = profile['embedding_spec']
    for address in (llm['url'], embed['url']):
        url = urlsplit(address)
        if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query or url.fragment:
            raise ValueError('Unsafe archived provider address')
    config = {
        'LLM_PROVIDER': llm['provider'], 'LLM_BASE_URL': llm['url'], 'LLM_MODEL': llm['model'],
        'LLM_MODEL_REVISION': llm['revision'], 'LLM_MODE': llm['mode'], 'LLM_THINKING': llm['thinking'],
        'LLM_MAX_INPUT_TOKENS': llm['max_input_tokens'], 'LLM_MAX_OUTPUT_TOKENS': llm['max_output_tokens'],
        'EMBEDDING_BASE_URL': embed['url'], 'EMBEDDING_PROVIDER': embed['provider'],
        'EMBEDDING_MODEL': embed['model'], 'EMBEDDING_DIM': embed['dimension'], 'EMBEDDING_MODE': embed['mode'],
        'EMBEDDING_BINDING': embed['binding'], 'EMBEDDING_MODEL_REVISION': embed['model_revision'],
        'EMBEDDING_TOKEN_LIMIT': embed['token_limit'], 'CHUNK_STRATEGY': profile['strategy'],
        'CHUNK_TOKENS': profile['chunk_tokens'], 'CHUNK_OVERLAP': profile['overlap'],
        'NORMALIZE_TERMS': str(profile['normalization']).lower(),
        'MODEL_CALLS_ENABLED': 'false', 'EMBEDDING_CALLS_ENABLED': 'false', 'KG_EMBEDDING_CALLS_ENABLED': 'false',
    }
    with (destination / '.env').open('x', encoding='utf-8') as stream:
        stream.write(''.join(f'{key}={json.dumps(str(value), ensure_ascii=False)}\n' for key, value in config.items()))
    return parent_id


def restore(archive, destination):
    destination = destination.resolve()
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError('Restore destination must be an empty directory')
    with ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read('bundle-manifest.json'))
        files = {name.replace('\\', '/'): value for name, value in manifest['files'].items()}
        names = bundle.namelist()
        if len(names) != len(set(names)) or set(names) != {*files, 'bundle-manifest.json'}:
            raise ValueError('Backup entries differ from the manifest')
        for name in names:
            member = PurePosixPath(name)
            if (member.is_absolute() or '..' in member.parts or '\\' in name or ':' in name
                    or not (destination / name).resolve().is_relative_to(destination)):
                raise ValueError(f'Unsafe backup path: {name}')
        destination.mkdir(parents=True, exist_ok=True)
        bundle.extractall(destination)
    for name, expected in files.items():
        if digest(destination / name) != expected:
            raise ValueError(f'Backup checksum differs: {name}')

    with closing(sqlite3.connect(destination / 'data/catalog.sqlite')) as db, db:
        documents = db.execute('SELECT id,name,sha256 FROM documents WHERE removed=0').fetchall()
        for ident, name, expected in documents:
            pdf = (destination / '课件' / name).resolve()
            if not pdf.is_relative_to(destination / '课件') or not pdf.is_file() or digest(pdf) != expected:
                raise ValueError(f'Course PDF missing or changed: {name}')
            db.execute('UPDATE documents SET path=? WHERE id=?', (str(pdf), ident))
    return {'destination': str(destination), 'verified_files': len(files), 'rebased_documents': len(documents),
            'read_only_graph_profile': restore_graph_profile(destination)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    print(json.dumps(restore(args.archive, args.destination), ensure_ascii=False))
