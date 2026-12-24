"""Read the published full-course text snapshot and search its local vectors."""

import asyncio
import json
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from threading import RLock

import httpx
import numpy as np

from backend.parsing import digest
from backend.runtime_client import RuntimeModelSession as LocalModelSession
from backend.source_state import valid_sources

DIMENSION = 1024
FORMAT = 'ocr-page-cosine-v1'
ALIAS = 'bge-m3-fp16-local'
QUERY_CAPS = {'requests': 4000, 'input_tokens': 32_768_000, 'output_tokens': 0}


def root_folder(root):
    return Path(root) / 'data' / 'course_text'


def index_folder(root, ident):
    if not isinstance(ident, str) or not re.fullmatch(r'[a-f0-9]{24}', ident):
        raise ValueError('课程文本索引版本无效')
    return root_folder(root) / 'versions' / ident


def read_json(path):
    return json.loads(path.read_text('utf-8'))


def read_db(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro&immutable=1', uri=True))


class CourseTextIndex:
    def __init__(self, directory):
        self.id = directory.name
        manifest = read_json(directory / 'ready.json')
        database = directory / 'pages.sqlite'
        if (manifest['id'] != self.id or manifest['format'] != FORMAT
                or manifest['dimension'] != DIMENSION or digest(database) != manifest['database_sha256']):
            raise ValueError('课程文本索引完整性校验失败')
        with read_db(database) as db:
            rows = db.execute('SELECT source,vector FROM pages ORDER BY ordinal').fetchall()
        if not rows or len(rows) != manifest['pages']:
            raise ValueError('课程文本索引页数不一致')
        self.sources = [json.loads(source) for source, _ in rows]
        self.vectors = np.stack([np.frombuffer(vector, dtype='<f4') for _, vector in rows])
        if self.vectors.shape != (len(rows), DIMENSION) or not np.isfinite(self.vectors).all():
            raise ValueError('课程文本索引向量无效')
        self.scope = {'kind': 'semantic_index', 'id': self.id, 'index_id': self.id,
                      'pages': len(rows), 'documents': manifest['documents'], 'model': ALIAS}

    def visible_documents(self, hashes):
        return {row['document_id'] for row in self.sources if hashes.get(row['document_id']) == row['document_sha256']}

    def visible_scope(self, allowed):
        return {**self.scope, 'pages': sum(row['document_id'] in allowed for row in self.sources),
                'documents': len(allowed)}

    def search(self, vector, *, limit=5, allowed_documents=None):
        vector = np.asarray(vector, dtype=np.float32)
        if vector.shape != (DIMENSION,) or not np.isfinite(vector).all():
            raise ValueError('查询向量无效')
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError('查询向量无效')
        scores = self.vectors @ (vector / norm)
        result = []
        for position in np.argsort(-scores, kind='stable'):
            source = self.sources[position]
            if allowed_documents is not None and source['document_id'] not in allowed_documents:
                continue
            result.append({**source, 'score': float(np.clip(scores[position], -1, 1)),
                           'score_type': 'dense_cosine'})
            if len(result) == limit:
                break
        return result


class CourseTextService:
    """A small pointer selects a complete snapshot for new searches."""

    def __init__(self, root, store, *, enabled, lock):
        self.root = Path(root)
        self.store = store
        self.enabled = enabled
        self.lock = lock
        self._cache_lock = RLock()
        self._index = None
        self._probe = (0.0, False)

    @property
    def pointer(self):
        return root_folder(self.root) / 'active.json'

    @property
    def configured(self):
        if not self.enabled:
            return False
        try:
            return read_json(self.pointer)['id'] is not None
        except FileNotFoundError:
            return False
        except (OSError, ValueError, KeyError, TypeError):
            # Report an invalid publication instead of silently searching another scope.
            return True

    def index(self):
        ident = read_json(self.pointer)['id']
        with self._cache_lock:
            if self._index is None or self._index.id != ident:
                self._index = CourseTextIndex(index_folder(self.root, ident))
            return self._index

    def allowed(self, index):
        return {r['document_id'] for r in valid_sources(self.store, index.sources)}

    def pages_by_document(self):
        try:
            index = self.index()
            allowed = self.allowed(index)
            result = {}
            for row in index.sources:
                if row['document_id'] in allowed:
                    result.setdefault(row['document_id'], []).append(row['page_start'])
            return result
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            return {}

    def _online(self):
        with self._cache_lock:
            checked_at, ready = self._probe
            if time.monotonic() - checked_at >= 5:
                try:
                    response = httpx.get('http://127.0.0.1:8779/props', timeout=1, trust_env=False)
                    ready = response.is_success and response.json().get('model_alias') == ALIAS
                except (httpx.HTTPError, ValueError):
                    ready = False
                self._probe = time.monotonic(), ready
            return ready

    def status(self):
        if not self.configured:
            return None
        try:
            index = self.index()
            scope = index.visible_scope(self.allowed(index))
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
            return {'available': False, 'reason': '全课语义索引无法加载，请核对已发布版本。', 'index': {'state': 'not_ready'}}
        ready = scope['pages'] > 0 and self._online()
        reason = '' if ready else ('没有可用的已发布课件页。' if not scope['pages'] else '本地 BGE-M3 向量服务暂不可用。')
        return {'available': ready, 'reason': reason, 'index': {**scope, 'state': 'ready' if ready else 'not_ready'}}

    async def search(self, question, limit=5, *, document_ids=None):
        query = question.strip()
        if not query:
            raise ValueError('请输入检索内容。')
        async with self.lock:
            return await asyncio.to_thread(self._search_sync, query, limit, document_ids)

    async def search_for_chat(self, question):
        pair = re.fullmatch(r'\s*[（(]1[）)]\s*([^\n]+?)\s*\n[ \t]*[（(]2[）)][ \t]*([^\n]+?)\s*', question)
        if not pair:
            return await self.search(question)
        async with self.lock:
            return await asyncio.to_thread(self._search_sync, pair.groups(), 4)

    def _search_sync(self, query, limit, document_ids=None):
        try:
            index = self.index()
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as error:
            raise ValueError('全课语义索引无法加载，请核对已发布版本。') from error
        allowed = self.allowed(index)
        if document_ids is not None:
            allowed &= set(document_ids)
        scope = index.visible_scope(allowed)
        if document_ids is not None:
            scope["document_ids"] = sorted(document_ids)
        multipart = isinstance(query, tuple)
        if multipart:
            scope["retrieval_parts"] = len(query)
        if not allowed:
            return scope, []
        if not self._online():
            raise ValueError('本地 BGE-M3 向量服务暂不可用。')
        model = LocalModelSession(root_folder(self.root) / 'query_runtime_v2' / index.id, caps=QUERY_CAPS)
        try:
            vectors = model.embed_sync(list(query) if multipart else [query])
        except httpx.HTTPError as error:
            raise ValueError('本地语义检索连接失败，请检查 BGE-M3 服务。') from error
        rankings = [index.search(vector, limit=limit, allowed_documents=allowed) for vector in vectors]
        if not multipart:
            return scope, rankings[0]
        found = {}
        for group in zip(*rankings):
            for row in group:
                found.setdefault(row['chunk_id'], row)
                if len(found) == limit:
                    return scope, list(found.values())
        return scope, list(found.values())
