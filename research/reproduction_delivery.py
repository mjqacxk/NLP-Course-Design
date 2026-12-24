"""Package and independently audit the completed development evidence, offline."""

import argparse
import ast
import hashlib
import json
import shutil
import socket
import sys
import zipfile
from pathlib import Path, PurePosixPath
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
FORMAT = 'lightrag-development-evidence-v1'
MANIFEST = 'evidence_manifest.json'
EXPECTED = 'research/completion/development_recomputed_analysis.json'
POINTER = 'research/completion/development_selector_pointer.json'


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def identity(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:24]


def code_closure(root, entries):
    """Collect the project's imports, leaving installed packages to the lockfile."""
    found = set()
    pending = list(entries)
    while pending:
        name = pending.pop()
        if name in found:
            continue
        found.add(name)
        path = root / name
        for node in ast.walk(ast.parse(path.read_text('utf-8-sig'))):
            if isinstance(node, ast.Import):
                imports = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 1:
                parts = [node.module] if node.module else [item.name for item in node.names]
                imports = ['.'.join(path.parent.relative_to(root).parts + (part,)) for part in parts]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports = [node.module]
            else:
                continue
            for module in imports:
                if not module.startswith(('research.', 'backend.')):
                    continue
                base = root.joinpath(*module.split('.'))
                source = base.with_suffix('.py') if base.with_suffix('.py').is_file() else base / '__init__.py'
                pending.append(source.relative_to(root).as_posix())
        for parent in path.relative_to(root).parents:
            package = (parent / '__init__.py').as_posix()
            if parent.parts and (root / package).is_file():
                pending.append(package)
    return found


def build(output, root=ROOT):
    root, output = Path(root).resolve(), Path(output).resolve()
    pointer = read(root / POINTER)
    study = (root / pointer['folder']).resolve()
    if study.parent != root / 'data/reproduction_local/development' or study.name != pointer['id']:
        raise ValueError('Only a completed development evidence folder can be packaged')
    protocol = read(study / 'protocol.json')
    expected = read(root / EXPECTED)
    if (expected['study_id'] != study.name or expected['role'] != 'development' or not expected['complete']
            or expected['analysis_source_sha256'] != digest(root / 'research/shared_graph_analysis.py')):
        raise ValueError('A verified offline development reconstruction is required')
    frozen = protocol['spec']['code_sha256']
    if any(digest(root / name) != value for name, value in frozen.items()):
        raise ValueError('A frozen development source file differs')
    if any(digest(study / 'results' / name) != value for name, value in expected['raw_result_hashes'].items()):
        raise ValueError('A development result changed after reconstruction')
    if any((study / 'inference' / ('ledger.sqlite' + suffix)).exists() for suffix in ('-wal', '-shm')):
        raise ValueError('Wait for the development ledger to close before packaging')
    names = code_closure(root, {'research/reproduction_delivery.py', 'research/shared_graph_analysis.py', *frozen})
    names.update(p.relative_to(root).as_posix() for p in study.rglob('*') if p.is_file())
    names.update((POINTER, EXPECTED, 'requirements.lock.txt', 'data/local_runtime/runtime_spec.json',
                  'research/completion/local_embedding_spec.json',
                  'data/large_local_studies/6467fa8d4c61772668098782/references.json',
                  'research/hotpot_model_pilot/evaluator-source.json',
                  'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py'))
    for name in names:
        path = root / name
        if not path.resolve().is_relative_to(root) or path.is_symlink() or path.name.startswith('.env'):
            raise ValueError('A delivery input is outside the selected evidence scope')
    files = {name: digest(root / name) for name in sorted(names)}
    manifest = {'format': FORMAT, 'id': identity(files), 'study_id': study.name, 'files': files,
                'questions': expected['questions'], 'outcomes': expected['outcomes'], 'scope': 'exposed development only',
                'python_version': sys.version.split()[0], 'contains_model_weights': False, 'requires_model_server': False}
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(root / name, arcname=name)
        archive.writestr(MANIFEST, json.dumps(manifest, ensure_ascii=False, indent=2))
    return {key: value for key, value in manifest.items() if key != 'files'} | {'files': len(files), 'archive_sha256': digest(output)}


def restore(archive, destination):
    destination = Path(destination).resolve()
    with zipfile.ZipFile(archive) as packed:
        manifest = json.loads(packed.read(MANIFEST))
        names = packed.namelist()
        files = manifest['files']
        if (manifest['format'] != FORMAT or manifest['id'] != identity(files) or set(names) != {*files, MANIFEST}
                or len(names) != len({name.casefold() for name in names})):
            raise ValueError('Archive membership or manifest identity differs')
        for name in files:
            path = PurePosixPath(name)
            if (path.as_posix() != name or path.is_absolute() or not path.parts or any(part in ('..', '.') for part in path.parts)
                    or ':' in name or '\\' in name or not (destination / name).resolve().is_relative_to(destination)):
                raise ValueError('Invalid archive member path')
        destination.mkdir(parents=True, exist_ok=False)
        for name, expected in files.items():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with packed.open(name) as source, target.open('xb') as output:
                shutil.copyfileobj(source, output)
            if digest(target) != expected:
                raise ValueError('Restored evidence digest differs: ' + name)
        (destination / MANIFEST).write_bytes(packed.read(MANIFEST))
    return {'id': manifest['id'], 'restored_files': len(files), 'destination': str(destination)}


def audit():
    manifest = read(ROOT / MANIFEST)
    files = manifest['files']
    if manifest['id'] != identity(files) or any(digest(ROOT / name) != value for name, value in files.items()):
        raise ValueError('The restored evidence has changed')
    attempts = []

    def deny(*args, **kwargs):
        attempts.append(1)
        raise AssertionError('Offline evidence audit attempted to use the network')

    with patch.object(socket.socket, 'connect', deny), patch.object(socket.socket, 'connect_ex', deny), patch.object(socket, 'getaddrinfo', deny):
        from research import shared_graph_analysis as analysis
        if analysis.ROOT != ROOT:
            raise ValueError('The scorer is not loading from the restored workspace')
        study = ROOT / read(ROOT / POINTER)['folder']
        actual = analysis.recompute(study, role='development')
    expected = read(ROOT / EXPECTED)
    if attempts or {k: v for k, v in expected.items() if k != 'checked_at'} != {k: v for k, v in actual.items() if k != 'checked_at'}:
        raise ValueError('Independent offline reconstruction differs from the preserved results')
    return {'id': manifest['id'], 'study_id': actual['study_id'], 'questions': actual['questions'], 'outcomes': actual['outcomes'],
            'verified_answer_receipts': len(actual['verified_answer_receipts']), 'full_metrics_equal': True,
            'verified_manifest_files': len(files), 'network_attempts': len(attempts), 'paid_api_requests': 0,
            'independent_effect_confirmed': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('build').add_argument('archive', type=Path)
    restore_parser = commands.add_parser('restore')
    restore_parser.add_argument('archive', type=Path)
    restore_parser.add_argument('destination', type=Path)
    commands.add_parser('audit')
    args = parser.parse_args()
    result = (build(args.archive) if args.command == 'build' else restore(args.archive, args.destination)
              if args.command == 'restore' else audit())
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
