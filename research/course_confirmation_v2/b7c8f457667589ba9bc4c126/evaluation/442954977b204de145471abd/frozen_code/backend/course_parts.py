"""Route explicit two-part questions without altering the frozen reader."""

import re
import time

from backend.answer_release import ReleasedCourseAnswerService


def question_parts(question):
    match = re.fullmatch(r'\s*[（(]1[）)]\s*([^\n]+[？?])\s*\n\s*[（(]2[）)]\s*([^\n]+[？?])\s*', question)
    return match.groups() if match else ()


def merge_parts(results, elapsed=None):
    first, second = results
    def merge_sources(field):
        return list({(row['document_id'], row['page_start'], row['page_end']): row
                     for result in results for row in result[field]}.values())
    if elapsed is None:
        elapsed = sum(r['timings']['total_s'] for r in results)
    return {**first, 'answer': '\n\n'.join(f'（{i}）{r["answer"]}' for i, r in enumerate(results, 1)),
            'citations': merge_sources('citations'), 'evidence': merge_sources('evidence'),
            'part_results': results, 'method': 'course_text_explicit_two_part',
            'timings': {'total_s': elapsed}, 'answer_cache_hit': all(r['answer_cache_hit'] for r in results),
            'usage_after': second['usage_after'], 'raw_answer': None}


def requested_page(text, question):
    match = re.search(r'《([^》]+)》\s*PDF\s*物理第\s*(\d+)\s*页[^\n]*仅使用这一页[。！!]?[\s]*$', question)
    if not match:
        return None
    name, raw_page = match.groups()
    index = text.index()
    allowed = text.allowed(index)
    page = int(raw_page)
    permitted = {(r['document_id'], page, page) for r in index.sources
                 if r['name'] == name and r['document_id'] in allowed and r['page_start'] == page}
    return index.visible_scope(allowed), permitted


class CoursePartsAnswerService(ReleasedCourseAnswerService):
    async def query(self, question, **kwargs):
        requested = requested_page(self.text, question)
        if requested is not None:
            scope, permitted = requested
            if permitted:
                result = await super().query(question, **kwargs)
                cited = {(r['document_id'], r['page_start'], r['page_end']) for r in result['citations']}
                if cited and cited <= permitted and result['index_id'] == scope['id']:
                    return result
                return {**result, 'answer': '本次未能从指定物理页取得足够证据，无法按指定页回答。',
                        'citations': [], 'evidence': [], 'citation_validation': 'scope_rejected'}
            return {'answer': '指定课件的物理页不在当前可检索范围内，证据不足，无法按指定页回答。',
                    'citations': [], 'evidence': [], 'raw_answer': None, 'scope': {**scope, 'kind': 'course_text_qa'},
                    'index_id': scope['id'], 'mode': 'course_text', 'method': 'course_text_unavailable_page',
                    'policy': 'explicit-page-guard-v1', 'model': 'none', 'answer_cache_hit': False,
                    'timings': {'total_s': 0.0}, 'usage_after': {'requests': 0}, 'paid_api_requests': 0}
        parts = question_parts(question)
        if not parts:
            return await super().query(question, **kwargs)
        began = time.perf_counter()
        answer_part = super().query
        results = [await answer_part(part, **kwargs) for part in parts]
        if results[0]['index_id'] != results[1]['index_id']:
            raise ValueError('回答期间课件索引已切换，请重新提问。')
        return merge_parts(results, time.perf_counter() - began)
