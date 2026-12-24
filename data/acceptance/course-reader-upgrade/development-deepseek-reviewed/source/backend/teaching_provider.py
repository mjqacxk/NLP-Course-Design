"""Teaching provider selection and the separately authorized course cloud budget."""
import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

from backend.atomic_io import write_json
from backend.config import Settings
from backend.course_reader import MODEL as LOCAL_MODEL
from backend.llm import DeepSeekClient, LLMError
from backend.source_focus import text_hash


def reader_profile(root):
    path = Path(root) / 'config/course_reader_provider.json'
    saved = json.loads(path.read_text('utf-8')) if path.exists() else {}
    provider = os.environ.get('COURSE_READER_PROVIDER', saved.get('provider', 'local'))
    if provider not in ('local', 'deepseek'):
        raise ValueError('课程问答模型配置无效。')
    return {'provider': provider, 'model': 'deepseek-flash' if provider == 'deepseek' else LOCAL_MODEL}


class TeachingDeepSeekClient(DeepSeekClient):
    def validate_content(self, content, finish, body):
        super().validate_content(content, finish, {k: v for k, v in body.items() if k != 'response_format'})
        try:
            value = json.loads(content)
            if (not isinstance(value, dict) or set(value) != {'sections', 'supplement', 'limitation'}
                    or not isinstance(value['sections'], list) or not isinstance(value['supplement'], str)
                    or not isinstance(value['limitation'], str)):
                raise ValueError('invalid explanation')
            for section in value['sections']:
                if (not isinstance(section, dict) or set(section) != {'text', 'citations'}
                        or not isinstance(section['text'], str) or not isinstance(section['citations'], list)
                        or not all(isinstance(key, str) for key in section['citations'])):
                    raise ValueError('invalid section')
        except ValueError:
            raise LLMError('在线课程讲解的 JSON 结构无效。') from None


class CloudReaderSession:
    def __init__(self, root, index_id, folder, *, transport=None):
        root = Path(root)
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        path = root / 'data/course_reader_authorization.json'
        grant = json.loads(path.read_text('utf-8')) if path.exists() else {}
        if grant.get('approved') is not True or grant.get('index_id') != index_id:
            raise ValueError('尚无匹配当前全课索引的在线问答授权。')
        configured = Settings(root=root, data_dir=root / 'data/course_reader_cloud')
        settings = SimpleNamespace(**vars(configured), llm_missing=configured.llm_missing,
                                   llm_spec={**configured.llm_spec, 'max_output_tokens': 1600}, index_id=index_id)
        settings.llm_authorization = path
        settings.enabled = True  # This feature has its own explicit course-scope grant.
        settings.llm_budget_id = grant['budget_id']
        settings.llm_max_output = 1600
        settings.llm_retries = 0
        caps = grant['llm_caps']
        settings.max_calls = caps['requests']
        settings.llm_input_cap, settings.llm_output_cap = caps['input_tokens'], caps['output_tokens']
        settings.llm_usd_cap = caps['cost']
        settings.llm_input_price, settings.llm_output_price = caps['input_price'], caps['output_price']
        settings.llm_cache_price = caps['cache_hit_price']
        self.client = TeachingDeepSeekClient(settings, transport=transport)
        self.client.require()
        self.documents = {row['id']: row['sha256'] for row in grant['scope']['documents']}
        self.last_call = dict.fromkeys(('requests', 'input_tokens_charged', 'output_tokens_charged'), 0)

    def validate_scope(self, evidence):
        if any(self.documents.get(row['document_id']) != row['document_sha256'] for row in evidence):
            raise ValueError('在线课程问答的课件不在已授权范围内。')

    def stats(self):
        status = self.client.ledger.status()
        return {'requests': status['requests'], 'input_tokens_charged': status['input_tokens_charged_to_cap'],
                'output_tokens_charged': status['output_tokens_charged_to_cap'],
                'cost_charged_to_cap': status['cost_charged_to_cap'], 'caps': status['caps']}

    def chat(self, messages, *, schema=None, max_tokens=1600):
        if max_tokens != 1600:
            raise ValueError('在线课程讲解采用固定的 1600 token 输出上限。')
        self.client.require()
        body = {'model': self.client.s.llm_model, 'messages': [*messages], 'temperature': 0,
                'max_tokens': max_tokens, 'stream': False, 'thinking': {'type': 'disabled'},
                'response_format': {'type': 'json_object'}}
        if schema:
            body['messages'][0] = {**messages[0], 'content': messages[0]['content']
                + '\n输出一个满足以下结构的 JSON 对象：' + json.dumps(schema, ensure_ascii=False)}
        bound = self.client.input_bound(body['messages'])
        if bound > self.client.s.llm_max_input:
            raise ValueError('在线课程讲解输入超出预留上限。')
        key = text_hash(json.dumps([self.client.s.llm_spec, self.client.s.index_id, body], ensure_ascii=False, sort_keys=True))
        path = self.folder / 'requests' / (key + '.json')
        if path.exists():
            saved = json.loads(path.read_text('utf-8'))
            if saved['answer_sha256'] != text_hash(saved['raw_answer']):
                raise ValueError('在线问答缓存内容已变更。')
            self.last_call = dict.fromkeys(self.last_call, 0)
            return saved['raw_answer']

        async def generate():
            return ''.join([part async for part in self.client._generate(body, bound)])

        raw = asyncio.run(generate())
        event = self.client.events[-1]
        self.last_call = {'requests': 1, 'input_tokens_charged': event['input_tokens'] or bound,
                          'output_tokens_charged': event['output_tokens'] or max_tokens}
        write_json(path, {'request_key': key, 'request': body, 'raw_answer': raw,
                          'answer_sha256': text_hash(raw), 'usage': event, 'paid_api_requests': 1})
        return raw
