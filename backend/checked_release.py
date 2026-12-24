"""Publish the checked reader through the same source and literal-text gate."""
import time

import httpx

from backend.answer_release import RELEASE_POLICY, repair_citations
from backend.evidence_answer import CAPS
from backend.evidence_answer_v2 import SourceBoundAnswerService
from backend.runtime_client import RuntimeModelSession
from backend.source_state import published_sources


class ReleasedCheckedAnswerService(SourceBoundAnswerService):
    async def query(self, question, **kwargs):
        began = time.perf_counter()
        target, _ = self.course.serving_folder()
        if target.name not in self.clients:
            self.clients[target.name] = RuntimeModelSession(
                self.course.root / 'data/runtime_answers' / RELEASE_POLICY / 'checked' / target.name, caps=CAPS)
        value = dict(await super().query(question, **kwargs))
        # The model's verdict remains a diagnostic about its candidate, not a certification.
        value['candidate_verification'] = value.pop('verification', None)
        try:
            published = await repair_citations(self.course.root, question, value)
        except (ValueError, RuntimeError, OSError, httpx.HTTPError):
            published = None
        if published:
            value = published
        else:
            value.update(answer='课程资料中证据不足，未取得可核对的原文回答。', citations=[], citation_validation='rejected')
        published_sources(self.course.store, value)
        if self.course.serving_folder()[0] != target:
            raise ValueError('回答期间图谱版本已切换，请重新提问。')
        value['release_policy'] = RELEASE_POLICY
        value['timings'] = {**value.get('timings', {}), 'total_s': time.perf_counter() - began}
        value['elapsed_s'] = value['timings']['total_s']
        value['usage_total'] = {key: value['usage_after'].get(key, 0) - value['usage_before'].get(key, 0)
            + value['quality_usage_after'].get(key, 0) - value['quality_usage_before'].get(key, 0)
            + value.get('citation_repair_usage', {}).get(key, 0)
            for key in ('requests', 'input_tokens_charged', 'output_tokens_charged')}
        value['answer_cache_hit'] = bool(value.get('evidence')) and value['usage_total']['requests'] == 0
        return value
