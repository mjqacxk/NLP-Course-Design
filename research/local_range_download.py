"""Bounded ranged download of a hash-pinned public GGUF; no inference."""

import argparse
import concurrent.futures
import json
import time
from pathlib import Path

import httpx

from backend.config import ROOT
from research.public_benchmark import sha256


def install(spec, base):
    base = Path(base)
    base.mkdir(parents=True, exist_ok=True)
    target = base / spec['filename']
    if target.exists():
        if sha256(target) != spec['sha256']:
            raise ValueError('Existing secondary model hash mismatch')
        return target
    parts = base / (spec['filename'] + '.parts')
    parts.mkdir(exist_ok=True)
    chunk = 16 * 1024 * 1024
    url = f"https://huggingface.co/{spec['repository']}/resolve/{spec['revision']}/{spec['filename']}"
    ranges = [(lo, min(lo + chunk, spec['bytes']) - 1) for lo in range(0, spec['bytes'], chunk)]
    def fetch(bounds):
        lo, hi = bounds
        path = parts / f'{lo}-{hi}.bin'
        if path.exists() and path.stat().st_size == hi - lo + 1:
            return
        for attempt in range(3):
            try:
                with httpx.Client(timeout=30, follow_redirects=True) as client:
                    with client.stream('GET', url, headers={'Range': f'bytes={lo}-{hi}'}) as response:
                        response.raise_for_status()
                        if response.status_code != 206 or response.headers.get('content-range') != f'bytes {lo}-{hi}/{spec["bytes"]}':
                            raise ValueError('Wrong download byte range')
                        began = time.monotonic()
                        with path.open('wb') as output:
                            for block in response.iter_bytes(65536):
                                if time.monotonic() - began > 90:
                                    raise TimeoutError('Model range stalled')
                                output.write(block)
                if path.stat().st_size != hi - lo + 1:
                    raise ValueError('Truncated model byte range')
                return
            except (httpx.HTTPError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(fetch, bounds) for bounds in ranges]
        for index, future in enumerate(concurrent.futures.as_completed(futures), 1):
            future.result()
            if index % 8 == 0:
                print(json.dumps({'model_chunks': index, 'total': len(ranges)}), flush=True)
    temporary = target.with_suffix('.part')
    with temporary.open('wb') as output:
        for lo, hi in ranges:
            with (parts / f'{lo}-{hi}.bin').open('rb') as source:
                while block := source.read(1024 * 1024):
                    output.write(block)
    if temporary.stat().st_size != spec['bytes'] or sha256(temporary) != spec['sha256']:
        raise ValueError('Secondary model SHA256 mismatch')
    temporary.rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text('utf-8'))
    print(json.dumps({'installed': str(install(spec, ROOT / 'data/local_runtime/secondary'))}), flush=True)


if __name__ == '__main__':
    main()
