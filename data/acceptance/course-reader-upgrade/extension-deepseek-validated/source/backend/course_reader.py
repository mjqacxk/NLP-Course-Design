"""Instruction-tuned local reader for teaching, separate from research inference."""
from backend.runtime_client import RuntimeModelSession

MODEL = 'qwen25-3b-instruct-q4km'
ENDPOINT = 'http://127.0.0.1:8780'


class CourseReaderSession(RuntimeModelSession):
    def chat(self, messages, *, schema=None, max_tokens=1600):
        if not 1 <= max_tokens <= 3072:
            raise ValueError('本地课程阅读器输出预算无效。')
        body = {'model': MODEL, 'messages': messages, 'temperature': 0, 'seed': 20261106,
                'repeat_penalty': 1.12, 'max_tokens': max_tokens, 'stream': False}
        if schema:
            body['response_format'] = {'type': 'json_schema', 'json_schema': {
                'name': 'result', 'strict': True, 'schema': schema}}
        response = self.request(ENDPOINT + '/v1/chat/completions', body, 'llm', output_reserve=max_tokens)
        return response['choices'][0]['message']['content']
