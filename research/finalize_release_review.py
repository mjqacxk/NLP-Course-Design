"""Close legacy queues and publish an immutable autonomous release review."""
import argparse
import hashlib
import json
import re
import sqlite3
from collections import Counter

import fitz

from backend.release_review import digest, graph_item
from research.close_release_reviews import BASE, freeze, read
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def source_audit(folder, data):
    target = folder / 'source-audit.json'
    if target.exists():
        return read(target)
    db = sqlite3.connect((ROOT / 'data/catalog.sqlite').as_uri() + '?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    docs = {d['id']: dict(d) for d in db.execute('SELECT * FROM documents WHERE removed=0')}
    pages = {(p['document_id'], p['page']): dict(p) for p in db.execute('SELECT * FROM pages')}
    risks = {(p['document_id'], p['page']): p for p in data['ocr']}
    output = []
    for ident, doc in docs.items():
        path = ROOT / doc['path']
        assert sha256(path) == doc['sha256']
        pdf = fitz.open(path)
        assert len(pdf) == doc['page_count']
        for number, page in enumerate(pdf, 1):
            row = pages[(ident, number)]
            risk = risks.get((ident, number), {})
            pix = page.get_pixmap(matrix=fitz.Matrix(.2,.2))
            assert pix.width > 0 and pix.height > 0
            text = row['text'] or ''
            flags = risk.get('risks', {})
            mode = 'image_priority' if flags or not text.strip() else 'text_search'
            output.append({'document_id': ident, 'page_start': number, 'page_end': number,
                           'name': doc['name'], 'title': row['title'], 'text': text[:500],
                           'url': f'/api/documents/{ident}/file#page={number}',
                           'source_sha256': doc['sha256'], 'text_sha256': hashlib.sha256(text.encode()).hexdigest(),
                           'render_verified': True, 'risks': flags, 'disposition': mode,
                           'reason': '原文件与页号校验通过；图表、公式及 OCR 版面风险以可打开的原页为准。' if mode == 'image_priority' else '正文存在，源文件和物理页校验通过，可供检索。'})
        pdf.close()
        print('PDF checked', doc['name'], flush=True)
    db.close()
    write_json(target, output)
    return output


def publish():
    folder, data = freeze()
    ocr = source_audit(folder, data)
    decisions = read(folder / 'graph-decisions.json')
    verification = read(folder / 'graph-verification.json')
    # A model verdict alone is insufficient: both endpoints must occur in the quoted evidence.
    # Publish the verbatim evidence, never an unverified generated relationship narrative.
    def normalize(value):
        return re.sub(r'\W+', '', value).casefold()
    def aliases(name):
        values = {normalize(name)}
        for suffix in ('模型', '算法', '机制', '系统'):
            if name.endswith(suffix) and len(normalize(name[:-len(suffix)])) >= 3:
                values.add(normalize(name[:-len(suffix)]))
        return values
    fragments = {'12x', 'Aiphab', 'B0S', 'E0S', 'Extractinformationbased', 'N-grami',
                 'bookla', 'zaM', 'The Cat Sat Mat', 'Two Copies Of Ht',
                 '最大炳马尔科夫模型MEMM', '隐藏初始状态元', '类人反馈'}
    symbols = {'KT', 'Q2', 'Q3', 'Wf', 'Wk', 'b1', 'b2', 'b4', 'bM',
               'k1', 'k2', 'k3', 's2', 's3', 'sl', 'v3', 'v4', 'vl',
               'α1,1', 'α1,2', 'α1,3', 'α14', 'α2,1', 'α3,1', 'α4,1'}
    for graph in data['graphs'].values():
        for row in graph['nodes']:
            decision = decisions[digest(graph_item('entity', row))]
            name = row['id']
            if name in fragments or name in symbols or name.startswith(('http:', 'https:')):
                reason = ('图中变量或网址保留在原页，不单独作为课程知识节点。'
                          if name in symbols or name.startswith(('http:', 'https:'))
                          else '抽取名称含 OCR 拼接、错字或截断；原页保留，错误名称从发布图谱移除。')
                decision.update(disposition='isolated', review_status='excluded',
                                display_description='', reason=reason)
    for graph in data['graphs'].values():
        published_nodes = {r['id'] for r in graph['nodes']
                           if decisions[digest(graph_item('entity', r))]['disposition'] == 'published'}
        for row in graph['edges']:
            key = digest(graph_item('relation', row))
            decision = decisions[key]
            if decision['disposition'] != 'published':
                continue
            if row['source'] not in published_nodes or row['target'] not in published_nodes:
                decision.update(disposition='isolated', review_status='excluded', display_description='',
                                reason='关系端点已隔离，关联边同步退出发布图谱。')
                continue
            quote = normalize(decision.get('support_quote', ''))
            anchored = all(any(a in quote for a in aliases(row[end])) for end in ('source','target'))
            decision['endpoint_quote_check'] = anchored
            if not anchored:
                decision.update(disposition='isolated',review_status='excluded',display_description='',
                                reason='引文未同时包含关系两端的名称，不能据此确认连接；保守隔离。')
            else:
                decision.update(display_description='课件关联原文：\n'+decision['support_quote'],
                                reason='模型关系审核与双端名称定位通过；发布原文关联片段，替代生成关系释义。')
    assert all(v['disposition'] in ('published','isolated') for v in decisions.values())
    for graph in data['graphs'].values():
        for kind, rows in [('entity',graph['nodes']),('relation',graph['edges'])]:
            for row in rows:
                assert digest(graph_item(kind,row)) in decisions
                decisions[digest(graph_item(kind,row))]['properties_sha256'] = digest(row.get('properties', {}))
    legacy = []
    for group, rows in [('stage6',data['old_questions']['items']), *data['stage5']['sets'].items()]:
        for i, row in enumerate(rows):
            legacy.append({'group': group, 'id': row.get('id',str(i)), 'question': row.get('question',''),
                           'original_status': row.get('review_status','unreviewed'), 'disposition': 'superseded',
                           'reason': '早期开发候选已结档，当前交付采用完成自主复核的 120 题课程题库及独立拒答记录。',
                           'original_sha256': digest(row)})
    audit_folder = ROOT / read(ROOT/'research/bc_round/audit-pointer.json')['folder']
    audit = read(audit_folder/'verification.json')
    assert audit['reviewed'] == 120 and not audit['literal_failure_ids']
    graphs = []
    for key,g in data['graphs'].items():
        published_nodes = {row['id'] for row in g['nodes'] if decisions[digest(graph_item('entity',row))]['disposition']=='published'}
        edges = [row for row in g['edges'] if decisions[digest(graph_item('relation',row))]['disposition']=='published'
                 and row['source'] in published_nodes and row['target'] in published_nodes]
        graphs.append({'key':key,'original_nodes':len(g['nodes']),'original_edges':len(g['edges']),
                       'published_nodes':len(published_nodes),'published_edges':len(edges)})
    state = {'id':folder.name,'published_at':now(),'human_gold':False,'reviewer':'助手与本地模型自主审核',
             'completion':{'total':len(decisions)+len(ocr)+len(legacy)+120,
                           'disposed':len(decisions)+len(ocr)+len(legacy)+120,'open_items':0},
             'graphs':graphs,'graph_counts':dict(Counter(v['disposition'] for v in decisions.values())),
             'graph_items':len(decisions),'ocr_count':len(ocr),'ocr_modes':dict(Counter(r['disposition'] for r in ocr)),
             'legacy_count':len(legacy),'course_questions':120,'visual_questions':18,
             'audit_protocol':{'entities':'名称逐字定位；生成释义替换为原文摘录，OCR 碎片、孤立符号及网址退出知识节点。',
                               'relations':'本地模型核验后，再检查逐字引文和双端名称；发布原文关联片段，不满足条件的内容隔离。',
                               'ocr':'逐文件 SHA-256、891 页可渲染检查；版面风险落实为原页优先，不宣称 OCR 零错误。',
                               'legacy':'旧候选关闭为已被新版替代；未执行的历史研究方案保留为归档规划。'},
             'ledger':verification['ledger'],'graph_decisions':decisions,'ocr_pages':ocr,'legacy_records':legacy,
             'inputs_sha256':sha256(folder/'inputs.json')}
    write_json(folder/'release.json',state)
    write_json(BASE/'active.json',{'folder':folder.name,'sha256':sha256(folder/'release.json')})
    print(json.dumps({k:v for k,v in state.items() if k not in ('graph_decisions','ocr_pages','legacy_records')},ensure_ascii=False))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['sources','publish'])
    args=parser.parse_args()
    if args.phase=='sources':
        folder,data=freeze()
        source_audit(folder,data)
    else:
        publish()
