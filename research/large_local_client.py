"""Hash-journaled, loopback-only inference for the larger frozen local studies."""

import json
import time
from pathlib import Path

import httpx

from research.hotpot_model_pilot import now, write_json
from research.paper_protocol import content_hash
from research.public_benchmark import sha256


class LocalStudyClient:
    def __init__(self, folder, model, port, *, transport=None):
        if (model, port) not in (('qwen3-4b-q4km', 8777), ('qwen25-3b-q4km', 8778)):
            raise ValueError('Only the two frozen local model endpoints are allowed')
        self.folder, self.model, self.port, self.transport = Path(folder), model, port, transport

    def require(self):
        with httpx.Client(timeout=20, trust_env=False, transport=self.transport) as client:
            response = client.get(f'http://127.0.0.1:{self.port}/props')
            response.raise_for_status()
        props = response.json()
        if props.get('model_alias') != self.model or props.get('total_slots') != 1:
            raise ValueError('Local server is not the frozen single-slot model')
        return props

    def invoke(self, messages):
        body = {'model': self.model, 'messages': messages, 'temperature': 0, 'seed': 20261106,
                'max_tokens': 192, 'stream': False, 'response_format': {'type': 'json_object'},
                'chat_template_kwargs': {'enable_thinking': False}}
        key = content_hash(body)
        path = self.folder / 'components' / (key + '.json')
        if path.exists():
            record = json.loads(path.read_text('utf-8'))
            if record['body_sha256'] != content_hash(body):
                raise ValueError('Cached local input changed')
            if record['status'] != 'success':
                raise RuntimeError('Unknown/failed local component retained without automatic retry')
            receipt = self.folder / 'requests' / record['receipt']
            if sha256(receipt) != record['receipt_sha256']:
                raise ValueError('Cached local raw response changed')
            return record['content'], receipt
        if len(list((self.folder / 'requests').glob('*.json'))) >= 8:
            raise RuntimeError('Per-question inference cap reached')
        write_json(path, {'status': 'running', 'body_sha256': content_hash(body), 'started_at': now()})
        record = {'id': key, 'request_json': body, 'started_at': now(), 'paid_api': False,
                  'endpoint': f'http://127.0.0.1:{self.port}/v1/chat/completions', 'local_model': self.model}
        started = time.perf_counter()
        receipt = self.folder / 'requests' / (key + '.json')
        try:
            with httpx.Client(timeout=180, trust_env=False, follow_redirects=False, transport=self.transport) as client:
                response = client.post(record['endpoint'], json=body)
            record['status_code'] = response.status_code
            record['response_json'] = response.json()
            response.raise_for_status()
            choice = record['response_json']['choices'][0]
            content = choice['message']['content']
            if choice.get('finish_reason') != 'stop' or not isinstance(content, str) or not content.strip() or choice['message'].get('reasoning_content'):
                raise ValueError('Incomplete or thinking-mode local response')
            record.update(elapsed_s=time.perf_counter() - started, completed_at=now())
            write_json(receipt, record)
            write_json(path, {'status': 'success', 'body_sha256': content_hash(body), 'content': content,
                              'receipt': receipt.name, 'receipt_sha256': sha256(receipt)})
            return content, receipt
        except Exception as exc:
            record.update(error=type(exc).__name__, elapsed_s=time.perf_counter() - started, completed_at=now())
            write_json(receipt, record)
            write_json(path, {'status': 'error', 'body_sha256': content_hash(body), 'error': type(exc).__name__})
            raise
