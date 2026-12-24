"""Retryable, locally bounded inference; frozen research clients keep their policy."""
import json
from pathlib import Path
import threading
import time

import httpx
import psutil

from backend.atomic_io import write_json
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now

_locks = {}
_guard = threading.Lock()


class RuntimeModelSession(LocalModelSession):
    def __init__(self, folder, *, caps=None, transport=None):
        self.folder = Path(folder).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.transport = transport
        self.caps = caps or {'requests': 1200, 'input_tokens': 8_000_000, 'output_tokens': 2_000_000}
        with _guard:
            self.lock = _locks.setdefault(str(self.folder), threading.RLock())
        with self.lock:
            path = self.folder / 'caps.json'
            if path.exists() and json.loads(path.read_text('utf-8')) != self.caps:
                raise ValueError('生产调用预算与已有工作区不一致')
            write_json(path, self.caps)
            with self.db() as db:
                db.execute('CREATE TABLE IF NOT EXISTS attempts(id TEXT PRIMARY KEY,request_key TEXT,attempt INTEGER,kind TEXT,state TEXT,input_reserve INTEGER,output_reserve INTEGER,receipt_sha256 TEXT,owner_pid INTEGER,owner_created REAL,UNIQUE(request_key,attempt))')

    def stats(self):
        with self.db() as db:
            used = db.execute('SELECT count(*),coalesce(sum(input_reserve),0),coalesce(sum(output_reserve),0) FROM attempts').fetchone()
            states = dict(db.execute('SELECT state,count(*) FROM attempts GROUP BY state'))
        return {'requests': used[0], 'input_tokens_charged': used[1], 'output_tokens_charged': used[2],
                'states': states, 'caps': self.caps, 'paid_api_requests': 0}

    def request(self, endpoint, body, kind, *, output_reserve=0):
        permitted = {'llm': 'http://127.0.0.1:8777/v1/chat/completions',
                     'embedding': 'http://127.0.0.1:8779/v1/embeddings'}
        course_reader = (kind == 'llm' and endpoint == 'http://127.0.0.1:8780/v1/chat/completions'
                         and body.get('model') == 'qwen25-3b-instruct-q4km')
        if endpoint != permitted.get(kind) and not course_reader:
            raise ValueError('Dedicated local endpoints required')
        key = content_hash([endpoint, body])
        with self.lock:
            with self.db() as db:
                db.execute('BEGIN IMMEDIATE')
                old = db.execute('SELECT id,state,receipt_sha256,attempt,owner_pid,owner_created FROM attempts WHERE request_key=? ORDER BY attempt DESC LIMIT 1', (key,)).fetchone()
                if old and old[1] == 'success':
                    receipt = self.folder / 'requests' / (old[0] + '.json')
                    if not receipt.is_file() or sha256(receipt) != old[2]:
                        raise ValueError('生产调用收据指纹不一致')
                    self.last_call = {'requests': 0, 'input_tokens_charged': 0, 'output_tokens_charged': 0}
                    return json.loads(receipt.read_text('utf-8'))['response_json']
                if old and old[1] == 'reserved':
                    try:
                        alive = abs(psutil.Process(old[4]).create_time() - old[5]) < .01
                    except (psutil.Error, TypeError):
                        alive = False
                    if alive:
                        raise RuntimeError('同一请求仍在执行，请稍后恢复原请求。')
                    db.execute("UPDATE attempts SET state='interrupted' WHERE id=?", (old[0],))
                attempt = old[3] + 1 if old else 1
                ident = content_hash([key, attempt])
                used = db.execute('SELECT count(*),coalesce(sum(input_reserve),0),coalesce(sum(output_reserve),0) FROM attempts').fetchone()
                if any(a > self.caps[k] for a, k in zip((used[0] + 1, used[1] + 8192, used[2] + output_reserve),
                                                       ('requests', 'input_tokens', 'output_tokens'))):
                    raise RuntimeError('本地调用预算已用完，请查看用量记录。')
                db.execute('INSERT INTO attempts VALUES (?,?,?,?,?,?,?,?,?,?)',
                           (ident, key, attempt, kind, 'reserved', 8192, output_reserve, None,
                            psutil.Process().pid, psutil.Process().create_time()))
            self.last_call = {'requests': 1, 'input_tokens_charged': 8192, 'output_tokens_charged': output_reserve}
            receipt = self.folder / 'requests' / (ident + '.json')
            record = {'id': ident, 'request_key': key, 'attempt': attempt, 'kind': kind,
                      'endpoint': endpoint, 'request_json': body, 'paid_api': False, 'started_at': now()}
            began = time.perf_counter()
            try:
                with httpx.Client(timeout=300, trust_env=False, follow_redirects=False, transport=self.transport) as client:
                    response = client.post(endpoint, json=body)
                record['status_code'] = response.status_code
                try:
                    record['response_json'] = response.json()
                except ValueError:
                    record['response_text'] = response.text[:2000]
                response.raise_for_status()
                value = record['response_json']
                if kind == 'llm':
                    choice = value['choices'][0]
                    if choice.get('finish_reason') != 'stop' or not choice['message'].get('content') or choice['message'].get('reasoning_content'):
                        raise ValueError('本地生成未完整结束')
                usage = value.get('usage', {})
                inputs, outputs = usage.get('prompt_tokens'), usage.get('completion_tokens', 0)
                if type(inputs) is not int or type(outputs) is not int or not 0 <= inputs <= 8192 or not 0 <= outputs <= output_reserve:
                    raise ValueError('本地调用的 token 用量缺失或超过预算')
                record.update(completed_at=now(), elapsed_s=time.perf_counter() - began)
                write_json(receipt, record)
                with self.db() as db:
                    db.execute("UPDATE attempts SET state='success',input_reserve=?,output_reserve=?,receipt_sha256=? WHERE id=?",
                               (inputs, outputs, sha256(receipt), ident))
                self.last_call.update(input_tokens_charged=inputs, output_tokens_charged=outputs)
                return value
            except Exception as error:
                record.update(error=type(error).__name__ + ': ' + str(error), completed_at=now(), elapsed_s=time.perf_counter() - began)
                write_json(receipt, record)
                with self.db() as db:
                    db.execute("UPDATE attempts SET state='failed',receipt_sha256=? WHERE id=?", (sha256(receipt), ident))
                raise
