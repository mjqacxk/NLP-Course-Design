"""Dedicated Phi reader requests; leave frozen Qwen and embedding clients intact."""

import json
import time

import httpx

from research.local_reproduction_client import LocalReproductionClient
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json

ENDPOINT = 'http://127.0.0.1:8780/v1/chat/completions'
MODEL = 'phi4-mini-q4km'


class SecondaryReaderClient(LocalReproductionClient):
    def request(self, endpoint, body, kind, *, output_reserve=0):
        if endpoint != ENDPOINT or kind != 'llm' or body.get('model') != MODEL:
            raise ValueError('The secondary reader only permits its dedicated local model endpoint')
        key = content_hash([endpoint, body])
        receipt = self.folder / 'requests' / (key + '.json')
        with self.lock:
            with self.db() as db:
                db.execute('BEGIN IMMEDIATE')
                old = db.execute('SELECT state,receipt_sha256 FROM requests WHERE id=?', (key,)).fetchone()
                if old:
                    if old[0] != 'success':
                        raise RuntimeError('Failed or unknown secondary component retained; explicit reconciliation required')
                    if not receipt.exists() or sha256(receipt) != old[1]:
                        raise ValueError('Secondary raw receipt hash differs')
                    return json.loads(receipt.read_text('utf-8'))['response_json']
                reserve = 8192
                used = db.execute('SELECT count(*),coalesce(sum(input_reserve),0),coalesce(sum(output_reserve),0) FROM requests').fetchone()
                if (used[0] + 1 > self.caps['requests'] or used[1] + reserve > self.caps['input_tokens']
                        or used[2] + output_reserve > self.caps['output_tokens']):
                    raise RuntimeError('Persistent secondary request/token cap reached')
                db.execute('INSERT INTO requests VALUES (?,?,?,?,?,NULL)', (key, kind, 'reserved', reserve, output_reserve))
            record = {'id': key, 'kind': 'secondary_llm', 'endpoint': endpoint, 'request_json': body,
                      'paid_api': False, 'started_at': now()}
            began = time.perf_counter()
            try:
                with httpx.Client(timeout=300, trust_env=False, follow_redirects=False, transport=self.transport) as client:
                    response = client.post(endpoint, json=body)
                record.update(status_code=response.status_code, response_json=response.json())
                response.raise_for_status()
                value = record['response_json']
                choice = value['choices'][0]
                if (choice.get('finish_reason') != 'stop' or not choice['message'].get('content')
                        or choice['message'].get('reasoning_content')):
                    raise ValueError('Secondary generation incomplete or reasoning enabled')
                inputs = value.get('usage', {}).get('prompt_tokens')
                outputs = value.get('usage', {}).get('completion_tokens')
                if (not isinstance(inputs, int) or not isinstance(outputs, int) or inputs < 0 or outputs < 0
                        or inputs > reserve or outputs > output_reserve):
                    raise ValueError('Secondary response lacks valid reserved token accounting')
                record.update(completed_at=now(), elapsed_s=time.perf_counter() - began)
                write_json(receipt, record)
                with self.db() as db:
                    db.execute('UPDATE requests SET state=?,input_reserve=?,output_reserve=?,receipt_sha256=? WHERE id=?',
                               ('success', inputs, outputs, sha256(receipt), key))
                return value
            except Exception as error:
                record.update(error=type(error).__name__ + ': ' + str(error), completed_at=now(), elapsed_s=time.perf_counter() - began)
                write_json(receipt, record)
                with self.db() as db:
                    db.execute('UPDATE requests SET state=?,receipt_sha256=? WHERE id=?', ('failed', sha256(receipt), key))
                raise

    def chat(self, messages, *, schema=None, max_tokens=256):
        if not 1 <= max_tokens <= 1024:
            raise ValueError('Secondary reader output cap must be within1..1024 tokens')
        body = {'model': MODEL, 'messages': messages, 'temperature': 0, 'seed': 20261106,
                'max_tokens': max_tokens, 'stream': False}
        if schema:
            body['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'result', 'strict': True, 'schema': schema}}
        return self.request(ENDPOINT, body, 'llm', output_reserve=max_tokens)['choices'][0]['message']['content']
