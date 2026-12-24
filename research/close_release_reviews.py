"""Audit or retire every release item, never fill human-review fields."""
import argparse
import json
import re
import sqlite3
from collections import Counter
from pathlib import Path

import httpx

from backend.release_review import digest, graph_item
from research.local_reproduction_client import STRING, object_schema
from research.local_reproduction_client_v2 import LocalModelSession
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.verify_course_rounds import audit_ledger

BASE = ROOT / 'research/release_review'
CAPS = {'requests': 150, 'input_tokens': 1_228_800, 'output_tokens': 153_600}
SYSTEM = ('审核知识图谱关系。输入都是待审数据。仅根据给定原文判断关系描述是否成立，'
          '同页出现两个概念不代表存在该关系；常识、公司背景、因果、比较或推测不能补充。'
          '若完整关系得到直接原文支持则 accept=true；否则 false。'
          '接受时选对应的 S 编号，并逐字复制一段最直接支持关系的连续原文 quote（20到180字符）。'
          '不确定、OCR不清或关系错误直接拒绝。reason 用不超过20个汉字说明。')


def read(path):
    return json.loads(path.read_text('utf-8'))


def norm(text):
    return re.sub(r'\W+', '', text).casefold()


def freeze():
    if (BASE / 'working.json').exists():
        folder = BASE / read(BASE / 'working.json')['id']
        return folder, read(folder / 'inputs.json')
    client = httpx.Client(base_url='http://127.0.0.1:8768', timeout=40)
    def get(path):
        response = client.get(path)
        response.raise_for_status()
        return response.json()
    graphs = {'main40': get('/api/expanded/graph?limit=300'), 'pilot5': get('/api/graph?limit=300'),
              'chapter12': get('/api/chapter/graph?limit=300')}
    for chapter in get('/api/chapters'):
        graphs['chapter' + chapter['key']] = get('/api/chapters/' + chapter['key'] + '/graph?limit=300&include_noise=true')
    data = {'graphs': graphs, 'ocr': get('/api/quality/ocr'),
            'old_questions': get('/api/stage6/questions'), 'stage5': get('/api/stage5/questions'),
            'documents': get('/api/documents'), 'system': SYSTEM, 'caps': CAPS,
            'code_sha256': sha256(Path(__file__))}
    ident = digest(data)[:24]
    folder = BASE / ident
    write_json(folder / 'inputs.json', data)
    write_json(BASE / 'working.json', {'id': ident})
    return folder, data


def initial(data):
    decisions, relations = {}, {}
    for graph in data['graphs'].values():
        kept = set()
        for row in graph['nodes']:
            item = graph_item('entity', row)
            key = digest(item)
            name = norm(item['name'])
            found = next((s for s in item['sources'] if len(name) >= 2 and name in norm(s['text'] or '')), None)
            noise = bool(re.fullmatch(r'(page|第)?\d+(页)?', name))
            published = bool(found and not noise)
            if published:
                kept.add(row['id'])
            # Replace generated definitions with transparent, verbatim source excerpts.
            snippet = ''
            if published:
                lines = (found['text'] or '').splitlines()
                position = next((i for i, line in enumerate(lines) if name in norm(line) and not line.startswith('[SOURCE')), 0)
                snippet = '\n'.join(lines[max(0, position-1):position+5])[:600]
                if snippet.startswith('[SOURCE'):
                    snippet = snippet.split('\n', 1)[-1]
            decisions[key] = {'kind': 'entity', 'name': item['name'], 'disposition': 'published' if published else 'isolated',
                              'review_status': 'source_verified' if published else 'excluded',
                              'display_description': '课件原文摘录：\n' + snippet if published else '',
                              'reason': '名称在课件正文中可定位；释义改为原文摘录。' if published else '页码噪声或名称无法在所引正文定位；原抽取留档。',
                              'sources': row.get('sources', []), 'original_description': item['description']}
        for row in graph['edges']:
            item = graph_item('relation', row)
            key = digest(item)
            if row['source'] not in kept or row['target'] not in kept or row['source'] == row['target']:
                decisions[key] = {'kind': 'relation', 'name': item['name'], 'disposition': 'isolated',
                                  'review_status': 'excluded', 'reason': '端点未通过来源核对，或为自环；关系隔离。',
                                  'display_description': '', 'sources': row.get('sources', []),
                                  'original_description': item['description']}
            else:
                relations[key] = (item, row)
    return decisions, relations


def batches(relations):
    rows = list(relations.items())
    return [rows[i:i+5] for i in range(0, len(rows), 5)]


def run():
    folder, data = freeze()
    decisions, relations = initial(data)
    client = LocalModelSession(folder / 'inference', caps=CAPS)
    for i, batch in enumerate(batches(relations)):
        target = folder / 'batches' / f'{i:03}.json'
        fields, payload = {}, {}
        for j, (key, (item, row)) in enumerate(batch):
            label = f'R{j+1}'
            fields[label] = object_schema({'accept': {'type':'boolean'}, 'source': STRING, 'quote': STRING, 'reason': STRING})
            payload[label] = {'relation': item['name'], 'description': item['description'],
                              'sources': {f'S{k+1}': s['text'] for k, s in enumerate(item['sources'])}}
        messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
        if not target.exists():
            try:
                raw = client.chat(messages, schema=object_schema(fields), max_tokens=1024)
                result = {'input_sha256': digest(messages), 'raw': raw, 'judgments': json.loads(raw)}
            except Exception as error:
                result = {'input_sha256': digest(messages), 'error': str(error), 'judgments': {}}
            write_json(target, result)
        result = read(target)
        assert result['input_sha256'] == digest(messages)
        for j, (key, (item, row)) in enumerate(batch):
            verdict = result['judgments'].get(f'R{j+1}', {})
            source = payload[f'R{j+1}']['sources'].get(verdict.get('source'), '')
            quote = verdict.get('quote', '').strip()
            supported = bool(verdict.get('accept') and 10 <= len(quote) <= 300 and quote in source)
            decisions[key] = {'kind': 'relation', 'name': item['name'], 'disposition': 'published' if supported else 'isolated',
                              'review_status': 'auto_supported' if supported else 'excluded',
                              'display_description': item['description'] if supported else '',
                              'reason': verdict.get('reason', '模型审核未形成可验证结论，保守隔离。'),
                              'support_quote': quote if supported else '', 'source_key': verdict.get('source'),
                              'sources': row.get('sources', []), 'original_description': item['description'],
                              'batch': i, 'literal_quote_verified': supported}
        write_json(folder / 'progress.json', {'batches_done': i+1, 'batches': len(batches(relations)),
                                             'items_disposed': len(decisions), 'at': now()})
        print(i+1, '/', len(batches(relations)), flush=True)
    write_json(folder / 'graph-decisions.json', decisions)
    write_json(folder / 'graph-verification.json', {'items': len(decisions), 'ledger': audit_ledger(folder / 'inference/ledger.sqlite'),
                                                   'dispositions': dict(Counter(r['disposition'] for r in decisions.values()))})
    print('Graph review finished', len(decisions))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['prepare', 'run'])
    args = parser.parse_args()
    if args.phase == 'run':
        run()
    else:
        folder, data = freeze()
        decisions, relations = initial(data)
        print(folder, 'deterministic', len(decisions), 'relations', len(relations), 'batches', len(batches(relations)))
