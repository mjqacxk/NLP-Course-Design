"""Recompute release coverage and verify evidence against the frozen input and live sources."""
import hashlib
import json
import sqlite3
from collections import Counter

from backend.release_review import digest, graph_item, release, reviewed_graph
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def verify():
    state = release(ROOT)
    folder = ROOT / 'research/release_review' / state['id']
    inputs = json.loads((folder / 'inputs.json').read_text('utf-8'))
    assert sha256(folder / 'inputs.json') == state['inputs_sha256']
    expected = {digest(graph_item(kind, row)) for graph in inputs['graphs'].values()
                for kind, rows in [('entity', graph['nodes']), ('relation', graph['edges'])] for row in rows}
    decisions = state['graph_decisions']
    assert expected == set(decisions)
    assert Counter(d['disposition'] for d in decisions.values()) == state['graph_counts']
    assert set(state['graph_counts']) <= {'published', 'isolated'}
    for d in decisions.values():
        assert d['reason']
        if d['disposition'] != 'published':
            continue
        if d['kind'] == 'relation':
            assert d['literal_quote_verified'] and d['endpoint_quote_check']
            assert any(d['support_quote'] in s['text'] for s in d['sources'])
            assert d['display_description'] == '课件关联原文：\n' + d['support_quote']
        else:
            snippet = d['display_description'].removeprefix('课件原文摘录：\n')
            assert snippet and any(snippet in s['text'] for s in d['sources'])
    for item in state['graphs']:
        g = reviewed_graph(ROOT, inputs['graphs'][item['key']])
        assert len(g['nodes']) == item['published_nodes']
        assert len(g['edges']) == item['published_edges']
    db = sqlite3.connect((ROOT / 'data/catalog.sqlite').as_uri() + '?mode=ro', uri=True)
    docs = {r[0]: r for r in db.execute('SELECT id,path,sha256,page_count FROM documents WHERE removed=0')}
    pages = {(r[0], r[1]): r[2] or '' for r in db.execute('SELECT document_id,page,text FROM pages') if r[0] in docs}
    for _, path, expected_sha, count in docs.values():
        assert sha256(ROOT / path) == expected_sha
    assert set(pages) == {(p['document_id'], p['page_start']) for p in state['ocr_pages']}
    for page in state['ocr_pages']:
        assert page['render_verified'] and page['disposition'] in ('image_priority', 'text_search')
        assert page['source_sha256'] == docs[page['document_id']][2]
        text = pages[(page['document_id'], page['page_start'])]
        assert hashlib.sha256(text.encode()).hexdigest() == page['text_sha256']
    db.close()
    originals = inputs['old_questions']['items'] + [r for rows in inputs['stage5']['sets'].values() for r in rows]
    assert Counter(digest(r) for r in originals) == Counter(r['original_sha256'] for r in state['legacy_records'])
    assert all(r['disposition'] == 'superseded' for r in state['legacy_records'])
    total = len(decisions) + len(pages) + len(originals) + state['course_questions']
    assert state['completion'] == {'total': total, 'disposed': total, 'open_items': 0}
    result = {'verified_at': now(), 'release_sha256': sha256(folder / 'release.json'),
              'items': total, 'open_items': 0, 'graph_decisions': len(decisions),
              'source_pages': len(pages), 'source_documents': len(docs), 'archived_records': len(originals),
              'new_model_requests': 0, 'passed': True}
    write_json(folder / 'release-verification.json', result)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    verify()
