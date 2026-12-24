"""Bounded live checks of the production teaching reader, not an accuracy benchmark."""
from datetime import datetime
import argparse
import json
from pathlib import Path
import re
import time
import uuid

import httpx

from backend.atomic_io import write_json
from backend.course_explanation import EXPLANATION_POLICY
from backend.teaching_provider import reader_profile

ROOT = Path(__file__).resolve().parents[1]


def ask(client, question, conversation_id=None):
    request_id = uuid.uuid4().hex
    response = client.post('/api/chat', json={'question': question, 'retrieval': 'course',
        'request_id': request_id, 'conversation_id': conversation_id})
    response.raise_for_status()
    run = client.get('/api/chat-runs/' + request_id).raise_for_status().json()
    if run['state'] != 'completed':
        raise AssertionError({'request_id': request_id, 'run': run, 'sse': response.text})
    saved = client.get('/api/conversations/' + run['conversation_id']).raise_for_status().json()[-1]
    assert saved['metadata'] == run['result']['metadata']
    return {'question': question, 'request_id': request_id, 'conversation_id': run['conversation_id'],
            'sse': response.text, **run['result']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-url', default='http://127.0.0.1:8768')
    args = parser.parse_args()
    model = reader_profile(ROOT)['model']
    began = time.perf_counter()
    output_path = ROOT / 'data/acceptance' / EXPLANATION_POLICY / datetime.now().strftime('%Y%m%d-%H%M%S') / 'verification.json'
    output = {'scope': 'Functional live cases; not an independent accuracy benchmark', 'policy': EXPLANATION_POLICY,
              'model': model, 'passed': False, 'cases': {}}
    with httpx.Client(base_url=args.base_url, timeout=300, trust_env=False) as client:
        state = client.get('/api/models/status').raise_for_status().json()['services']['course_answer']
        assert state['available'] and state['policy'] == EXPLANATION_POLICY and state['model'] == model
        cases = [
            ('lstm', 'lstm是什么'),
            ('comparison', 'RNN 和 LSTM 有什么区别？'),
            ('bert', 'BERT 的两项预训练任务是什么？'),
            ('hmm', '什么是隐马尔可夫模型？'),
            ('specified_page', '只根据《lec9 RNN&LSTM.pdf》第69页解释遗忘门的作用。'),
            ('missing_page', '只根据《lec9 RNN&LSTM.pdf》第9999页解释LSTM是什么？'),
            ('unavailable_information', '课程2027年尚未公布的期末试题与标准答案是什么？'),
            ('followup', '它的输入门和输出门分别控制什么？'),
            ('cached_lstm', 'lstm是什么'),
        ]
        seen_urls = set()
        for name, question in cases:
            conversation = output['cases']['lstm']['conversation_id'] if name == 'followup' else None
            value = ask(client, question, conversation)
            output['cases'][name] = value
            write_json(output_path, output)
            metadata, answer = value['metadata'], value['answer']
            if name in ('missing_page', 'unavailable_information'):
                assert metadata['citations'] == [] and '证据不足' in answer
                if name == 'missing_page':
                    assert metadata['usage']['requests'] == 0
            else:
                assert metadata['citations'] and metadata['citation_validation'] == 'explanation_source_bound'
                assert metadata['policy'] == EXPLANATION_POLICY and metadata['model'] == model
                assert '可核对的课件原文' not in answer
                for source in metadata['citations']:
                    assert f"span={source['citation_id']}" in answer
                    assert source['text'][source['excerpt_start']:source['excerpt_end']] == source['excerpt']
            if name in ('lstm', 'cached_lstm'):
                prose = re.sub(r'\[SOURCE[^\]]+\]', '', answer)
                assert re.search(r'LSTM|长短时记忆', prose, re.I)
                assert all(gate in prose for gate in ('遗忘门', '输入门', '输出门'))
                assert not re.search(r'四个门|细胞状态门|候选记忆门', prose)
            if name == 'comparison':
                assert 'RNN' in answer and 'LSTM' in answer
                assert metadata['grounding']['comparison_subjects'] == ['RNN', 'LSTM']
            if name == 'bert':
                assert re.search(r'MLM|掩码|遮[盖蔽]', answer, re.I) and re.search(r'NSP|上下句检测|下一句|句子预测', answer, re.I)
                assert not re.search(r'同一段落|文档旋转|句子排列|文本填充', answer)
            if name == 'specified_page':
                assert {row['page_start'] for row in metadata['citations']} == {69}
            if name == 'followup':
                assert '输入门' in answer and '输出门' in answer
            if name == 'cached_lstm':
                assert metadata['answer_cache_hit']
                assert metadata['usage']['requests'] == 0
            for source in metadata['citations']:
                url = source['url'].split('#')[0]
                if url not in seen_urls:
                    with client.stream('GET', url) as file_response:
                        assert file_response.status_code == 200
                    seen_urls.add(url)
            print(name + ': passed', flush=True)
        output.update(passed=True, seconds=time.perf_counter() - began)
        write_json(output_path, output)
    print(json.dumps({'passed': True, 'cases': len(cases), 'evidence': str(output_path)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
