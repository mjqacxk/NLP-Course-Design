"""Resume the identical frozen row selection with a bounded public-download rate."""

import json
import time
from pathlib import Path

import httpx

from research.public_benchmark import sha256
from research.reproduction_io import now, write_json

ROOT = Path(__file__).resolve().parents[1]
RealClient = httpx.Client
ATTEMPTS = 0


class SlowPublicClient(RealClient):
    def get(self, url, **kwargs):
        global ATTEMPTS
        if not str(url).startswith('https://datasets-server.huggingface.co/rows?'):
            raise ValueError('This download controller only permits the frozen public rows endpoint')
        if ATTEMPTS >= 200:
            raise RuntimeError('Public-download invocation limit reached; cached raw rows retained')
        time.sleep(3)
        ATTEMPTS += 1
        response = super().get(url, **kwargs)
        with (ROOT / 'tmp/validation-download-attempts.jsonl').open('a', encoding='utf-8') as out:
            out.write(json.dumps({'url': str(url), 'status': response.status_code, 'time': now(),
                                  'controller_sha256': sha256(Path(__file__)), 'paid_model_request': False}) + '\n')
        if response.status_code == 429:
            # Respect the provider's wait within this bounded worker. The caller
            # retains its existing one retry; this layer does not add attempts.
            delay = response.headers.get('retry-after', '60')
            time.sleep(min(60, max(3, int(delay) if delay.isdigit() else 60)))
        return response


if __name__ == '__main__':
    write_json(ROOT / 'research/completion/validation_download_control.json',
               {'source_sha256': sha256(Path(__file__)), 'minimum_spacing_s': 3, 'invocation_attempt_cap': 200,
                'selection_code_changed': False, 'model_calls': 0, 'started_at': now()})
    httpx.Client = SlowPublicClient
    from research.shared_graph_dataset import prepare
    print(json.dumps(prepare(), ensure_ascii=False))
