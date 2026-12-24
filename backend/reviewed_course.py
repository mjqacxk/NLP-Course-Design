"""Production graph uses an isolated audited index; research keeps original CourseDemo."""
import json
import sqlite3
import time
from contextlib import closing
from types import SimpleNamespace

import httpx

from backend.course_demo import CourseDemo, QUERY_CAPS
from backend.release_review import release
from backend.answer_release import RELEASE_POLICY, repair_citations
from backend.source_state import valid_sources, published_sources
from backend.source_focus import bind_evidence
from backend.serving_manifest import verify
from backend.store import Store
from backend.text_baseline import pack_chunks, rrf
from research.local_graph_runtime import make_rag
from backend.runtime_client import RuntimeModelSession as LocalModelSession


class ReviewedCourseDemo(CourseDemo):
    def __init__(self, root, enabled=False, store=None):
        super().__init__(root, enabled)
        self.store = store

    def serving_folder(self):
        base = (self.root / 'data/course_design/reviewed').resolve()
        pointer = self.root / 'data/course_design/reviewed-active.json'
        record = json.loads(pointer.read_text('utf-8'))
        target = (self.root / record['folder']).resolve()
        if not target.is_relative_to(base):
            raise ValueError('审定图谱路径无效')
        state = release(self.root)
        ready = json.loads((target / 'ready.json').read_text('utf-8'))
        if not state or ready['release_id'] != state['id'] or record['release_id'] != state['id']:
            raise ValueError('审定图谱与审核版本不一致')
        self.manifest = verify(target, record)
        if self.manifest['documents'] != {r['document_id']: r['source_sha256'] for r in state['ocr_pages']}:
            raise ValueError('服务索引的来源版本与审核不一致')
        return target, ready

    def status(self):
        result = {'enabled': self.enabled, 'ready': False, 'model': 'qwen3-4b-q4km',
                  'embedding_model': 'bge-m3-fp16-local', 'pages': 40, 'paid_api': False,
                  'runtime_version': 'gap-repairs-v1', 'request_cap': QUERY_CAPS['requests']}
        if not self.enabled:
            return result
        try:
            target, ready = self.serving_folder()
            if time.monotonic() - self.health_checked >= 5:
                with httpx.Client(timeout=1, trust_env=False) as health:
                    self.services_online = all(health.get(f'http://127.0.0.1:{port}/props').json().get('model_alias') == alias
                        for port, alias in ((8777, 'qwen3-4b-q4km'), (8779, 'bge-m3-fp16-local')))
                self.health_checked = time.monotonic()
            ledger = target / 'query_runtime_v2/ledger.sqlite'
            attempts = 0
            if ledger.exists():
                with closing(sqlite3.connect(ledger.as_uri() + '?mode=ro', uri=True)) as db:
                    attempts = db.execute('SELECT count(*) FROM attempts').fetchone()[0]
            return {**result, 'index_id':target.name, 'index':ready, 'reviewed':True,
                    'ready': self.services_online, 'reason': '' if self.services_online else '本地模型服务尚未就绪',
                    'requests_used':attempts}
        except (OSError, ValueError, KeyError, sqlite3.Error, httpx.HTTPError) as error:
            return {**result,'ready':False,'reason':str(error)}

    async def get(self):
        if not self.enabled:
            raise ValueError('本地课程演示未启用')
        target, _ = self.serving_folder()
        if self.instance is None:
            self.client = LocalModelSession(target / 'query_runtime_v2', caps=QUERY_CAPS)
            self.instance = make_rag(target / 'graph', 'course_demo', self.client)
            await self.instance.initialize_storages()
            self.serving_id = target.name
        if self.serving_id != target.name:
            raise ValueError('审定图谱已更新，请重启问答服务')
        return self.instance, target

    async def query(self, question, *, mode='hybrid', method='fusion', history=None, search_only=False,
                    verify_short_facts=False):
        from lightrag import QueryParam
        if mode not in ('naive', 'local', 'global', 'hybrid', 'mix') or method not in ('bm25', 'bge', 'lightrag', 'fusion'):
            raise ValueError('无效课程检索配置')
        began = time.perf_counter()
        async with self.lock:
            rag, target = await self.get()
            if self.store is None:
                self.store = Store(self.root / 'data')
            before = self.client.stats()
            rows = json.loads((target / 'sources.json').read_text('utf-8'))
            expected = getattr(self, 'manifest', {}).get('documents', {})
            visible = valid_sources(self.store, rows, expected=expected)
            from backend.course_parts import requested_page
            all_pages = {(r['document_id'], r['page_start']) for r in visible}
            scope = {'kind': 'knowledge_graph', 'pages': len(all_pages), 'id': target.name, 'index_id': target.name}
            page_index = SimpleNamespace(sources=visible, visible_scope=lambda allowed: scope)
            requested = requested_page(SimpleNamespace(index=lambda: page_index,
                allowed=lambda index: {r['document_id'] for r in visible}), question)
            if requested is not None:
                scope, permitted = requested
                visible = [r for r in visible if (r['document_id'], r['page_start'], r['page_end']) in permitted]
            sources = {r['chunk_id']: bind_evidence(r, target.name, question) for r in visible}
            query = question
            if history and any(w in question for w in ('它', '这个', '上面', '继续', '那么')):
                previous = next((r['content'] for r in reversed(history[-2:]) if r['role'] == 'user'), '')
                query = previous[:300] + '\n' + question
            raw = {}
            if not sources:
                ranking = []
            elif method == 'bm25':
                ranking = self.lexical(target, query)
            elif method == 'bge':
                ranking = [r['id'] for r in await rag.chunks_vdb.query(query, top_k=12)]
            else:
                raw = await rag.aquery_data(query, QueryParam(mode=mode, enable_rerank=False, top_k=10,
                    chunk_top_k=12, max_entity_tokens=800, max_relation_tokens=800, max_total_tokens=4000))
                ranking = [r['chunk_id'] for r in raw.get('data', {}).get('chunks', [])]
                if method == 'fusion':
                    ranking = rrf(ranking, self.lexical(target, query))
            evidence, budget = pack_chunks([sources[k] for k in ranking if k in sources], 2800, limit=4)
            result = {'answer': '找到以下可用课件片段。' if evidence and search_only else '课程资料中证据不足，未取得能回答问题的课件原文。',
                      'citations': evidence if search_only else [], 'evidence': evidence, 'raw_answer': None,
                      'raw_retrieval': raw, 'method': method, 'mode': mode, 'index_id': target.name,
                      'context': budget, 'scope': scope,
                      'usage_before': before, 'usage_after': self.client.stats(),
                      'answer_cache_hit': bool(evidence) and not search_only and before['requests'] == self.client.stats()['requests'],
                      'model': 'bge-m3-fp16-local' if search_only else 'qwen3-4b-q4km',
                      'policy': RELEASE_POLICY, 'release_policy': RELEASE_POLICY,
                      'citation_validation': 'source_state_checked', 'paid_api_requests': 0, 'reviewed_graph': True}
            if scope.get('scope_issue'):
                result['answer'] = '未能识别指定页范围，请用《完整课件名》第 N 页标明 PDF 物理页后重试。'
            if evidence and not search_only:
                repaired = await repair_citations(self.root, question, result)
                if repaired:
                    result = repaired
                else:
                    result['citation_validation'] = 'rejected'
            published_sources(self.store, result, expected=expected)
            if self.serving_folder()[0] != target:
                raise ValueError('回答期间图谱版本已更新，请重新提问。')
            elapsed = time.perf_counter() - began
            result.update(elapsed_s=elapsed, timings={**result.get('timings', {}), 'total_s': elapsed})
            result['usage_total'] = {key: result['usage_after'].get(key, 0) - before.get(key, 0)
                + result.get('citation_repair_usage', {}).get(key, 0)
                for key in ('requests', 'input_tokens_charged', 'output_tokens_charged')}
            return result
