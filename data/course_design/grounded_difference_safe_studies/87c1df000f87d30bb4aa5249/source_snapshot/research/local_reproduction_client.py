"""Local-only, schema-aware model callbacks with persistent request reservations."""

import asyncio
import json
import sqlite3
import threading
import time
from pathlib import Path

import httpx
import numpy as np

from research.reproduction_io import now, write_json
from research.paper_protocol import content_hash
from research.public_benchmark import sha256


def object_schema(properties):
    return {'type': 'object', 'properties': properties, 'required': list(properties), 'additionalProperties': False}


STRING = {'type': 'string'}
ENTITY_SCHEMA = object_schema({
    'entities': {'type': 'array', 'maxItems': 12, 'items': object_schema({
        'name': STRING, 'type': STRING, 'description': STRING})},
    'relationships': {'type': 'array', 'maxItems': 12, 'items': object_schema({
        'source': STRING, 'target': STRING, 'keywords': STRING, 'description': STRING})},
})
KEYWORD_SCHEMA = object_schema({key: {'type': 'array', 'maxItems': 8, 'items': STRING}
                                for key in ('high_level_keywords', 'low_level_keywords')})
ANSWER_SCHEMA = object_schema({'answer': STRING, 'citations': {'type': 'array', 'items': STRING}})


class LocalReproductionClient:
    """One process-wide lock; successful inputs resume, uncertain ones never silently repeat."""

    def __init__(self, folder, *, caps=None, transport=None):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.transport = transport
        self.lock = threading.RLock()
        self.caps = caps or {'requests': 1200, 'input_tokens': 8_000_000, 'output_tokens': 2_000_000}
        path = self.folder / 'caps.json'
        if path.exists() and json.loads(path.read_text('utf-8')) != self.caps:
            raise ValueError('Local caps differ from frozen workspace')
        write_json(path, self.caps)
        with self.db() as db:
            db.execute('CREATE TABLE IF NOT EXISTS requests (id TEXT PRIMARY KEY, kind TEXT, state TEXT, input_reserve INTEGER, output_reserve INTEGER, receipt_sha256 TEXT)')

    def db(self):
        return sqlite3.connect(self.folder / 'ledger.sqlite', timeout=30)

    def stats(self):
        with self.db() as db:
            row = db.execute('SELECT count(*),coalesce(sum(input_reserve),0),coalesce(sum(output_reserve),0) FROM requests').fetchone()
            states = dict(db.execute('SELECT state,count(*) FROM requests GROUP BY state').fetchall())
        return {'requests': row[0], 'input_tokens_charged': row[1], 'output_tokens_charged': row[2], 'states': states,
                'caps': self.caps, 'paid_api_requests': 0}

    def request(self, endpoint, body, kind, *, output_reserve=0):
        permitted = {'llm': 'http://127.0.0.1:8777/v1/chat/completions',
                     'embedding': 'http://127.0.0.1:8779/v1/embeddings'}
        if endpoint != permitted[kind]:
            raise ValueError('Dedicated local endpoints required')
        key = content_hash([endpoint, body])
        receipt = self.folder / 'requests' / (key + '.json')
        with self.lock:
            with self.db() as db:
                db.execute('BEGIN IMMEDIATE')
                old = db.execute('SELECT state,receipt_sha256 FROM requests WHERE id=?', (key,)).fetchone()
                if old:
                    if old[0] != 'success':
                        raise RuntimeError('Failed or unknown local component retained; explicit reconciliation required')
                    if not receipt.exists() or sha256(receipt) != old[1]:
                        raise ValueError('Local raw receipt hash differs')
                    return json.loads(receipt.read_text('utf-8'))['response_json']
                input_reserve = 8192
                used = db.execute('SELECT count(*),coalesce(sum(input_reserve),0),coalesce(sum(output_reserve),0) FROM requests').fetchone()
                if (used[0] + 1 > self.caps['requests'] or used[1] + input_reserve > self.caps['input_tokens']
                        or used[2] + output_reserve > self.caps['output_tokens']):
                    raise RuntimeError('Persistent local request/token cap reached')
                db.execute('INSERT INTO requests VALUES (?,?,?,?,?,NULL)', (key, kind, 'reserved', input_reserve, output_reserve))
            record = {'id': key, 'kind': kind, 'endpoint': endpoint, 'request_json': body, 'paid_api': False, 'started_at': now()}
            began = time.perf_counter()
            try:
                with httpx.Client(timeout=300, trust_env=False, follow_redirects=False, transport=self.transport) as client:
                    response = client.post(endpoint, json=body)
                record['status_code'] = response.status_code
                record['response_json'] = response.json()
                response.raise_for_status()
                value = record['response_json']
                if kind == 'llm':
                    choice = value['choices'][0]
                    if choice.get('finish_reason') != 'stop' or not choice['message'].get('content') or choice['message'].get('reasoning_content'):
                        raise ValueError('Local generation incomplete or reasoning enabled')
                usage = value.get('usage', {})
                inputs, outputs = usage.get('prompt_tokens'), usage.get('completion_tokens', 0)
                if not isinstance(inputs, int) or not isinstance(outputs, int) or inputs < 0 or outputs < 0:
                    raise ValueError('Missing local token accounting')
                if inputs > input_reserve or outputs > output_reserve:
                    raise ValueError('Local response exceeds reserved token envelope')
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

    def chat(self, messages, *, schema=None, max_tokens=1800):
        if not 1 <= max_tokens <= 3072:
            raise ValueError('Local output token cap outside fixed context')
        body = {'model': 'qwen3-4b-q4km', 'messages': messages, 'temperature': 0, 'seed': 20261106,
                'max_tokens': max_tokens, 'stream': False, 'chat_template_kwargs': {'enable_thinking': False}}
        if schema:
            body['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'result', 'strict': True, 'schema': schema}}
        value = self.request('http://127.0.0.1:8777/v1/chat/completions', body, 'llm', output_reserve=max_tokens)
        return value['choices'][0]['message']['content']

    async def llm(self, prompt, system_prompt=None, history_messages=None, **kwargs):
        messages = ([{'role': 'system', 'content': system_prompt}] if system_prompt else [])
        messages += list(history_messages or []) + [{'role': 'user', 'content': prompt}]
        schema = None
        combined = (system_prompt or '') + '\n' + prompt
        if kwargs.get('response_format') or kwargs.get('keyword_extraction'):
            schema = ENTITY_SCHEMA if 'entities' in combined and ('---Input Text---' in combined or 'relationships' in combined) else KEYWORD_SCHEMA
        return await asyncio.to_thread(self.chat, messages, schema=schema, max_tokens=3072 if schema == ENTITY_SCHEMA else 1024)

    def embed_sync(self, texts):
        if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError('Nonempty texts required')
        vectors = []
        for first in range(0, len(texts), 4):
            batch = texts[first:first + 4]
            value = self.request('http://127.0.0.1:8779/v1/embeddings',
                                 {'model': 'bge-m3-fp16-local', 'input': batch, 'encoding_format': 'float'}, 'embedding')
            data = sorted(value['data'], key=lambda row: row['index'])
            matrix = np.asarray([row['embedding'] for row in data], dtype=np.float32)
            if matrix.shape != (len(batch), 1024) or not np.isfinite(matrix).all() or np.any(np.linalg.norm(matrix, axis=1) < 1e-8):
                raise ValueError('Invalid local BGE-M3 vectors')
            vectors.extend(matrix / np.linalg.norm(matrix, axis=1, keepdims=True))
        return np.asarray(vectors)

    async def embed(self, texts, **_kwargs):
        return await asyncio.to_thread(self.embed_sync, texts)
