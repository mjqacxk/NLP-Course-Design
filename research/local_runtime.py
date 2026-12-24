"""Pinned portable llama.cpp and public Qwen weights, isolated from production."""

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

import httpx

from backend.config import ROOT
from research.public_benchmark import sha256, write_json

MODEL = {'repository': 'Qwen/Qwen3-4B-GGUF', 'revision': 'bc640142c66e1fdd12af0bd68f40445458f3869b',
         'filename': 'Qwen3-4B-Q4_K_M.gguf', 'bytes': 2497280256,
         'sha256': '7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5'}
TAG = 'b12143'


def download(url, target, checksum, length):
    target = Path(target)
    if target.is_file():
        if target.stat().st_size != length or sha256(target) != checksum:
            raise ValueError('Existing runtime asset checksum differs')
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + '.part')
    offset = partial.stat().st_size if partial.exists() else 0
    with httpx.Client(timeout=httpx.Timeout(60, connect=30), follow_redirects=True) as client:
        with client.stream('GET', url, headers={'Range': f'bytes={offset}-'} if offset else {}) as response:
            response.raise_for_status()
            if offset and (response.status_code != 206 or not response.headers.get('content-range', '').startswith(f'bytes {offset}-')):
                offset = 0
            count, announced = offset, offset
            with partial.open('ab' if offset else 'wb') as output:
                for block in response.iter_bytes(1024 * 1024):
                    count += len(block)
                    if count > length:
                        raise ValueError('Public asset exceeds recorded size')
                    output.write(block)
                    if count - announced >= 128 * 1024 * 1024:
                        print(json.dumps({'asset': target.name, 'received_mb': count // 1048576, 'total_mb': length // 1048576}), flush=True)
                        announced = count
    if partial.stat().st_size != length or sha256(partial) != checksum:
        raise ValueError('Downloaded public asset checksum differs')
    partial.rename(target)


def install(root=ROOT):
    folder = Path(root) / 'data/local_runtime'
    metadata = folder / 'runtime_spec.json'
    if metadata.exists():
        spec = json.loads(metadata.read_text('utf-8'))
    else:
        with httpx.Client(timeout=35) as client:
            response = client.get(f'https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{TAG}')
            response.raise_for_status()
            release = response.json()
        asset = next(a for a in release['assets'] if a['name'] == f'llama-{TAG}-bin-win-vulkan-x64.zip')
        if not asset.get('digest', '').startswith('sha256:'):
            raise ValueError('Official release checksum required')
        spec = {'runtime_repository': 'ggml-org/llama.cpp', 'tag': TAG, 'asset': asset['name'],
                'url': asset['browser_download_url'], 'sha256': asset['digest'][7:], 'bytes': asset['size'], 'model': MODEL,
                'network_inference_allowed': False, 'backend': 'Vulkan', 'gpu': 'RTX 4060 Laptop 8GB'}
        write_json(metadata, spec)
    if spec['model'] != MODEL or spec['tag'] != TAG:
        raise ValueError('Pinned local runtime configuration changed')
    archive = folder / spec['asset']
    download(spec['url'], archive, spec['sha256'], spec['bytes'])
    destination = folder / TAG
    destination.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        for member in bundle.infolist():
            resolved = (destination / member.filename).resolve()
            if not resolved.is_relative_to(destination.resolve()):
                raise ValueError('Archive member escapes runtime folder')
            if resolved.is_file():
                with bundle.open(member) as entry:
                    expected = hashlib.file_digest(entry, 'sha256').hexdigest()
                if sha256(resolved) == expected:
                    continue
            bundle.extract(member, destination)
    weights = folder / MODEL['filename']
    download(f"https://huggingface.co/{MODEL['repository']}/resolve/{MODEL['revision']}/{MODEL['filename']}", weights, MODEL['sha256'], MODEL['bytes'])
    spec['installed_files'] = {path.relative_to(folder).as_posix(): sha256(path) for path in destination.rglob('*') if path.is_file()}
    spec['weights_sha256_verified'] = sha256(weights)
    write_json(metadata, spec)
    write_json(Path(root) / 'research/local_study/runtime_spec.json', spec)
    print(json.dumps({'installed': True, 'runtime': str(destination), 'weights': weights.name}), flush=True)
    return spec


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    install()


if __name__ == '__main__':
    main()
