"""Run a bounded functional smoke check against the repaired localhost app."""
import json
from pathlib import Path
import time
import uuid

import httpx

from backend.atomic_io import write_json
from research.reproduction_io import now

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'research/current_gap_fixes/live-verification.json'


def chat(client, question, *, retrieval='course', policy='standard'):
    request_id = uuid.uuid4().hex
    response = client.post('/api/chat', json={'question': question, 'retrieval': retrieval,
        'request_id': request_id, 'answer_policy': policy, 'mode': 'hybrid', 'course_method': 'bm25'})
    response.raise_for_status()
    events = []
    for block in response.text.split('\n\n'):
        lines = block.splitlines()
        if len(lines) >= 2 and lines[0].startswith('event: '):
            events.append({'type': lines[0][7:], 'data': json.loads(lines[1][6:])})
    assert not any(e['type'] == 'error' for e in events), events
    assert any(e['type'] == 'done' for e in events), events
    run = client.get('/api/chat-runs/' + request_id).raise_for_status().json()
    assert run['state'] == 'completed'
    saved = client.get('/api/conversations/' + run['conversation_id']).raise_for_status().json()[-1]
    assert saved['metadata'] == run['result']['metadata']
    return {'question': question, 'request_id': request_id, 'events': events, **run['result']}


def main():
    began = time.perf_counter()
    output = {'at': now(), 'scope': 'Functional smoke cases; not an independent accuracy benchmark', 'cases': {}}
    with httpx.Client(base_url='http://127.0.0.1:8768', timeout=300, trust_env=False) as client:
        status = client.get('/api/course-demo/status').raise_for_status().json()
        assert status['ready'] and status['runtime_version'] == 'gap-repairs-v1'
        rules = client.get('/api/course-rules').raise_for_status().json()
        bpe = rules['rules']['bpe']['source']
        cases = [('bert', 'BERT 的两项预训练任务是什么？', 'course', 'standard'),
                 ('specified_page', f'请只根据《{bpe["name"]}》第{bpe["page_start"]}页回答：BPE 第一轮如何选择字符对？', 'course', 'standard'),
                 ('missing_page', f'请只根据《{bpe["name"]}》第9999页回答：BPE 是什么，仅使用这一页？', 'course', 'standard'),
                 ('unrecognized_page', '请只根据课件的第二十七页解释 BPE？', 'course', 'standard'),
                 ('graph_missing_page', f'请只根据《{bpe["name"]}》第9999页回答 BPE 是什么？', 'lightrag', 'standard'),
                 ('split_scope', f'（1）请只根据《{bpe["name"]}》第9999页回答 BPE 是什么？\n（2）什么是语言模型？', 'course', 'standard'),
                 ('graph', 'BERT 的两项预训练任务是什么？', 'lightrag', 'standard'),
                 ('checked_graph', 'BERT 的两项预训练任务是什么？', 'lightrag', 'evidence_checked')]
        for name, question, retrieval, policy in cases:
            value = chat(client, question, retrieval=retrieval, policy=policy)
            metadata = value['metadata']
            if name in ('missing_page', 'unrecognized_page', 'graph_missing_page'):
                assert not metadata['citations'] and metadata['usage']['requests'] == 0
            elif name == 'split_scope':
                assert metadata['part_diagnostics'][0]['citation_validation'] == 'scope_unavailable'
                assert metadata['scope']['parts'][0]['pages'] == 0
            else:
                expected = 'explanation_source_bound' if retrieval == 'course' else 'literal_excerpt_checked'
                assert metadata['citations'] and metadata['citation_validation'] == expected
            if name == 'specified_page':
                assert all(r['document_id'] == bpe['document_id'] and r['page_start'] == bpe['page_start'] for r in metadata['citations'])
            for source in metadata['citations']:
                assert client.get(source['url'].split('#')[0]).status_code == 200
            output['cases'][name] = value
            write_json(OUTPUT, output)
            print(name + ': passed', flush=True)
        numeric_status = client.get('/api/course-numeric/status').raise_for_status().json()
        assert numeric_status['runtime_version'] == 'gap-repairs-v1'
        numeric = client.post('/api/course-numeric/query', json={
            'question': numeric_status['examples'][0]['question'], 'mode': 'hybrid', 'calibrate': True}).raise_for_status().json()
        from backend.numeric_grounding import scalar_answer
        assert numeric['source_validation'] == 'current_pdf_sha256_checked' and numeric['citations']
        assert scalar_answer(numeric['calibrated_answer']) == '10'
        output['cases']['numeric_pilot'] = numeric
        print('numeric_pilot: passed', flush=True)
        catalog = client.get('/api/course-rounds/dataset/latest').raise_for_status().json()
        assert catalog['manifest']['n'] == len(catalog['questions']) == 240
        followup = client.get('/api/research/course-followup').raise_for_status().json()
        assert len(followup) == 4 and all(r['verified'] for r in followup.values())
        assert client.get('/api/course-demo/status').raise_for_status().json()['ready']
        output.update(passed=True, seconds=time.perf_counter() - began,
                      catalog_n=240, catalog_version=catalog['manifest']['id'], verified_studies=4)
        write_json(OUTPUT, output)
    print(json.dumps({'passed': True, 'cases': len(output['cases']), 'seconds': output['seconds']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
