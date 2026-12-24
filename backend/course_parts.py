"""Route explicit two-part questions without altering the frozen reader."""

from copy import copy
import re
import time
from types import SimpleNamespace

from backend.answer_release import ReleasedCourseAnswerService
from backend.text_baseline import tokens
from backend.source_state import published_sources


def question_parts(question):
    match = re.fullmatch(r'\s*[（(]1[）)]\s*([^\n]+[？?])\s*\n\s*[（(]2[）)]\s*([^\n]+[？?])\s*', question)
    return match.groups() if match else ()


def merge_parts(results, elapsed=None):
    first, second = results
    def merge_sources(field):
        return list({(row['document_id'], row['page_start'], row['page_end'], row.get('citation_id')): row
                     for result in results for row in result[field]}.values())
    if elapsed is None:
        elapsed = sum(r['timings']['total_s'] for r in results)
    timings = {key: sum(r.get('timings', {}).get(key, 0) for r in results)
               for key in {k for r in results for k in r.get('timings', {})}}
    timings['total_s'] = elapsed
    contexts = [r.get('context', {}) for r in results]
    def sums(field):
        return {key: sum(r.get(field, {}).get(key, 0) for r in results)
                for key in ('requests', 'input_tokens_charged', 'output_tokens_charged')}
    validation = 'partially_withheld'
    if all(r.get('citations') for r in results):
        validation = ('explanation_source_bound' if any(r.get('citation_validation') == 'explanation_source_bound' for r in results)
                      else 'literal_excerpt_checked')
    return {**first, 'answer': '\n\n'.join(f'（{i}）{r["answer"]}' for i, r in enumerate(results, 1)),
            'citations': merge_sources('citations'), 'evidence': merge_sources('evidence'),
            'part_results': results, 'method': 'course_text_explicit_two_part',
            'scope': {'kind': 'course_text_qa_parts', 'id': first['index_id'],
                      'parts': [r.get('scope', {}) for r in results]},
            'timings': timings, 'answer_cache_hit': all(r['answer_cache_hit'] for r in results),
            'context': {'context_tokens': sum(c.get('context_tokens', 0) for c in contexts),
                        'budget': sum(c.get('budget', 0) for c in contexts), 'parts': contexts},
            'usage_total': sums('usage_total'), 'citation_repair_usage': sums('citation_repair_usage'),
            'paid_api_requests': sum(r.get('paid_api_requests', 0) for r in results),
            'part_diagnostics': [{key: r.get(key) for key in ('index_id', 'scope', 'timings', 'context', 'usage_total',
                'citation_validation', 'answer_cache_hit', 'citation_repair_usage')} for r in results],
            'citation_validation': validation,
            'usage_after': second['usage_after'], 'raw_answer': None}


def requested_page(text, question):
    matches = list(re.finditer(r'《([^》]+)》\s*(?:的\s*)?(?:PDF\s*)?(?:物理\s*)?第?\s*(\d+)'
                              r'(?:\s*[-–—至到]\s*(\d+))?\s*页', question, re.IGNORECASE))
    if text is None:
        return None
    if not matches:
        page_words = re.search(r'(?:第\s*)?(?:\d+|[一二三四五六七八九十百零〇两]+)\s*页', question)
        if page_words and any(word in question for word in ('仅', '只', '根据', '引用', '物理', 'PDF', '课件')):
            index = text.index()
            return {**index.visible_scope(text.allowed(index)), 'pages': 0, 'documents': 0,
                    'scope_issue': 'unrecognized_page_constraint'}, set()
        return None
    index = text.index()
    allowed = text.allowed(index)
    def normalize(s):
        return re.sub(r'\s+|\.(pdf|pptx)$', '', s.casefold())
    permitted, requested = set(), []
    for match in matches:
        name, start, stop = match.groups()
        start, stop = int(start), int(stop or start)
        requested.append({'name': name, 'start': start, 'end': stop})
        rows = [r for r in index.sources if normalize(r['name']) == normalize(name)
                and r['document_id'] in allowed and start <= r['page_start'] <= stop]
        if start < 1 or stop < start or stop - start > 50 or {r['page_start'] for r in rows} != set(range(start, stop + 1)):
            return {**index.visible_scope(allowed), 'pages': 0, 'documents': 0, 'requested_pages': requested}, set()
        permitted.update((r['document_id'], r['page_start'], r.get('page_end', r['page_start'])) for r in rows)
    return {**index.visible_scope(allowed), 'pages': len(permitted),
            'documents': len({r[0] for r in permitted}), 'requested_pages': requested}, permitted


class ScopedText:
    """A page-constrained view prevents dense or anchor expansion outside the scope."""
    def __init__(self, text, scope, permitted):
        self.base, self.scope, self.permitted = text, scope, permitted
        self.lock, self.store = text.lock, text.store

    def index(self):
        index = self.base.index()
        if index.id != self.scope['id']:
            raise ValueError('检索期间索引版本已切换，请重新提问。')
        sources = [r for r in index.sources if (r['document_id'], r['page_start'], r['page_end']) in self.permitted]
        return SimpleNamespace(id=index.id, sources=sources, scope=self.scope,
                               visible_scope=lambda allowed: self.scope)

    def allowed(self, index):
        return self.base.allowed(self.base.index()) & {r[0] for r in self.permitted}

    async def search(self, question, limit=10):
        index = self.index()
        allowed = self.allowed(index)
        anchors = set(tokens(question))
        rows = [r for r in index.sources if r['document_id'] in allowed]
        rows.sort(key=lambda row: -len(anchors & set(tokens(row['text']))))
        return self.scope, rows[:limit]


class DocumentText:
    def __init__(self, base, ids):
        self.base, self.ids = base, frozenset(ids)
        self.lock, self.store = base.lock, base.store

    def index(self):
        return self.base.index()

    def status(self):
        return self.base.status()

    def allowed(self, index):
        return self.base.allowed(index) & self.ids

    async def search(self, question, limit=5):
        return await self.base.search(question, limit, document_ids=self.ids)


class CoursePartsAnswerService(ReleasedCourseAnswerService):
    def within_documents(self, ids):
        child = copy(self)
        child.text = DocumentText(self.text, ids)
        return child

    async def query(self, question, **kwargs):
        parts = question_parts(question)
        if parts:
            began = time.perf_counter()
            results = [await self.query(part, **kwargs) for part in parts]
            if results[0]['index_id'] != results[1]['index_id']:
                raise ValueError('回答期间课件索引已切换，请重新提问。')
            result = merge_parts(results, time.perf_counter() - began)
            if isinstance(self.text, DocumentText):
                result['scope']['document_ids'] = sorted(self.text.ids)
            if self.text is not None and hasattr(self.text, 'store'):
                published_sources(self.text.store, result)
            return result
        requested = requested_page(self.text, question)
        if requested and isinstance(self.text, DocumentText):
            requested[0]["document_ids"] = sorted(self.text.ids)
        if requested is not None:
            scope, permitted = requested
            if permitted:
                child = ReleasedCourseAnswerService(self.root, ScopedText(self.text, scope, permitted),
                                                    caps=self.caps, explain=self.explain)
                child.clients, child.lock = self.clients, self.lock
                result = await child.query(question, **kwargs)
                cited = {(r['document_id'], r['page_start'], r['page_end']) for r in result['citations']}
                if cited and cited <= permitted and result['index_id'] == scope['id']:
                    return result
                return {**result, 'answer': '本次未能从指定物理页取得足够证据，无法按指定页回答。',
                        'citations': [], 'evidence': [], 'citation_validation': 'scope_rejected'}
            message = ('未能识别指定页范围，请用《完整课件名》第 N 页标明 PDF 物理页后重试。'
                       if scope.get('scope_issue') else '指定课件的物理页不在当前可检索范围内，证据不足，无法按指定页回答。')
            return {'answer': message,
                    'citations': [], 'evidence': [], 'raw_answer': None, 'scope': {**scope, 'kind': 'course_text_qa'},
                    'index_id': scope['id'], 'mode': 'course_text', 'method': 'course_text_unavailable_page',
                    'policy': 'explicit-page-guard-v1', 'model': 'none', 'answer_cache_hit': False,
                    'citation_validation': 'scope_unavailable', 'context': {'context_tokens': 0, 'budget': 0},
                    'timings': {'total_s': 0.0}, 'usage_after': {'requests': 0},
                    'usage_total': {'requests': 0, 'input_tokens_charged': 0, 'output_tokens_charged': 0},
                    'paid_api_requests': 0}
        return await super().query(question, **kwargs)
