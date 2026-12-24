"""A durable full-course request survives SSE disconnects and duplicate submits."""
import asyncio
import json
import os
import uuid
import weakref

import psutil
from fastapi import HTTPException

from backend.store import now
from research.paper_protocol import content_hash
from backend.source_state import answer_metadata

_managers = weakref.WeakValueDictionary()


class ChatRuns:
    def __init__(self, store, service, tasks):
        self.store, self.service, self.tasks = store, service, tasks
        self.instance = uuid.uuid4().hex
        self.running, self.conversations = {}, {}
        self.owner_created = psutil.Process().create_time()
        _managers[self.instance] = self
        store.execute('CREATE TABLE IF NOT EXISTS chat_runs(id TEXT PRIMARY KEY,identity TEXT,conversation_id TEXT,state TEXT,stage TEXT,result TEXT,error TEXT,owner_pid INTEGER,created_at TEXT,updated_at TEXT)')
        fields = {row['name'] for row in store.rows('PRAGMA table_info(chat_runs)')}
        for name, kind in [('user_message_id', 'INTEGER'), ('owner_created', 'REAL'), ('owner_instance', 'TEXT')]:
            if name not in fields:
                store.execute(f'ALTER TABLE chat_runs ADD COLUMN {name} {kind}')
        for row in store.rows("SELECT * FROM chat_runs WHERE state IN ('queued','running')"):
            try:
                alive = bool(row['owner_created']) and abs(psutil.Process(row['owner_pid']).create_time() - row['owner_created']) < .01
                if row['owner_pid'] == os.getpid():
                    manager = _managers.get(row['owner_instance'])
                    alive = alive and manager is not None and row['id'] in manager.running
            except (psutil.Error, TypeError):
                alive = False
            if not alive:
                store.execute("UPDATE chat_runs SET state='interrupted',error='上次服务中断，请检查记录后重新提问',updated_at=? WHERE id=?", (now(), row['id']))

    def reserve(self, ident, question, conversation, execution_identity='course'):
        identity = content_hash([question, conversation, execution_identity])
        with self.store.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            old = db.execute('SELECT * FROM chat_runs WHERE id=?', (ident,)).fetchone()
            if old:
                if old['identity'] != identity:
                    raise HTTPException(409, '请求编号已用于另一问题')
                return dict(old), False
            conversation = conversation or uuid.uuid4().hex
            stamp = now()
            db.execute('INSERT OR IGNORE INTO conversations VALUES (?,?,?)', (conversation, question[:50], stamp))
            message = db.execute("INSERT INTO messages(conversation_id,role,content,metadata,created_at) VALUES (?,'user',?,'{}',?)", (conversation, question, stamp))
            db.execute('INSERT INTO chat_runs(id,identity,conversation_id,state,stage,owner_pid,created_at,updated_at,user_message_id,owner_created,owner_instance) VALUES (?,?,?,?,?,?,?,?,?,?,?)',
                       (ident, identity, conversation, 'queued', 'queued', os.getpid(), stamp, stamp,
                        message.lastrowid, self.owner_created, self.instance))
        return self.get(ident), True

    def get(self, ident):
        rows = self.store.rows('SELECT * FROM chat_runs WHERE id=?', (ident,))
        if not rows:
            raise HTTPException(404, '请求记录不存在')
        row = rows[0]
        if row['result']:
            row['result'] = json.loads(row['result'])
        return row

    async def execute(self, ident, question, conversation, queue, service=None):
        lock = self.conversations.setdefault(conversation, asyncio.Lock())
        async with lock:
            await self._execute(ident, question, conversation, queue, service or self.service)

    async def _execute(self, ident, question, conversation, queue, service):
        self.store.execute("UPDATE chat_runs SET state='running',updated_at=? WHERE id=?", (now(), ident))

        async def stage(kind, message):
            self.store.execute('UPDATE chat_runs SET stage=?,updated_at=? WHERE id=?', (kind, now(), ident))
            await queue.put(('status', {'stage': kind, 'message': message}))
        boundary = self.get(ident)['user_message_id']
        history = self.store.rows('''SELECT m.role,m.content FROM messages m
            LEFT JOIN chat_runs r ON m.role='assistant' AND json_extract(m.metadata,'$.request_id')=r.id
            WHERE m.conversation_id=? AND coalesce(r.user_message_id,m.id)<?
            ORDER BY coalesce(r.user_message_id,m.id) DESC,(m.role='assistant') DESC LIMIT 2''',
            (conversation, boundary))
        history.reverse()
        try:
            await stage('checking', '已接收问题，正在检查问答服务')
            readiness = await asyncio.to_thread(service.status)
            if not readiness['available']:
                raise ValueError(readiness.get('reason') or '问答服务暂不可用，可先查原文')
            value = await service.query(question, history=history, on_stage=stage)
            metadata = answer_metadata(value)
            metadata.update(usage=value.get('usage_total', value['usage_after']), request_id=ident, api_execution_version='durable-local-v3')
            result = {'answer': value['answer'], 'metadata': metadata}
            with self.store.connect() as db:
                db.execute("INSERT INTO messages(conversation_id,role,content,metadata,created_at) VALUES (?,'assistant',?,?,?)", (conversation, value['answer'], json.dumps(metadata, ensure_ascii=False), now()))
                db.execute("UPDATE chat_runs SET state='completed',result=?,updated_at=? WHERE id=?", (json.dumps(result, ensure_ascii=False), now(), ident))
        except asyncio.CancelledError:
            self.store.execute("UPDATE chat_runs SET state='interrupted',error='服务关闭，结果待核对',updated_at=? WHERE id=?", (now(), ident))
            raise
        except Exception as error:
            self.store.execute("UPDATE chat_runs SET state='failed',error=?,updated_at=? WHERE id=?", (str(error), now(), ident))
        finally:
            await queue.put(None)

    def start(self, ident, question, conversation, *, service=None, execution_identity='course'):
        row, fresh = self.reserve(ident, question, conversation, execution_identity)
        queue = None
        if fresh:
            queue = asyncio.Queue()
            task = asyncio.create_task(self.execute(ident, question, row['conversation_id'], queue, service))
            self.running[ident] = task
            self.tasks.add(task)
            task.add_done_callback(self.tasks.discard)
            task.add_done_callback(lambda done: self.running.pop(ident, None))
        return ident, row, queue

    async def stream(self, prepared):
        ident, row, queue = prepared

        def event(kind, data):
            return 'event: ' + kind + '\ndata: ' + json.dumps(data, ensure_ascii=False) + '\n\n'
        yield event('start', {'conversation_id': row['conversation_id'], 'request_id': ident})
        if queue is not None:
            while True:
                update = await queue.get()
                if update is None:
                    break
                yield event(*update)
        row = self.get(ident)
        if row['state'] == 'completed':
            value = row['result']
            yield event('evidence', value['metadata'])
            yield event('token', {'text': value['answer']})
            yield event('done', value['metadata'])
        elif row['state'] in ('queued', 'running'):
            yield event('pending', {'request_id': ident, 'message': '请求正在后台执行，请恢复原请求查看结果'})
        else:
            yield event('error', {'message': row['error'] or '请求未完成，记录已保存', 'request_id': ident})
