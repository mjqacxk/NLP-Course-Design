"""Evidence-bound release decisions, separate from human Gold review storage."""
import copy
import hashlib
import json
import sqlite3
from pathlib import Path

from fastapi import APIRouter, HTTPException


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def graph_item(kind, row):
    return {'kind': kind, 'name': row['id'] if kind == 'entity' else row['source'] + ' ↔ ' + row['target'],
            'source': row.get('source'), 'target': row.get('target'),
            'description': row.get('properties', {}).get('description', ''),
            'sources': [{k: s.get(k) for k in ('document_id', 'page_start', 'page_end', 'text')} for s in row.get('sources', [])]}


def release(root):
    base = Path(root) / 'research/release_review'
    pointer = base / 'active.json'
    if not pointer.exists():
        return None
    record = json.loads(pointer.read_text('utf-8'))
    path = (base / record['folder']).resolve()
    if not path.is_relative_to(base.resolve()):
        raise ValueError('审核版本路径无效')
    raw = (path / 'release.json').read_bytes()
    if hashlib.sha256(raw).hexdigest() != record['sha256']:
        raise ValueError('审核记录校验失败')
    return json.loads(raw)


def reviewed_graph(root, graph, store=None):
    state = release(root)
    if state is None:
        return graph
    reviewed = state['graph_decisions']
    output = copy.deepcopy(graph)
    original_nodes, original_edges = len(graph['nodes']), len(graph['edges'])
    for key, kind in [('nodes', 'entity'), ('edges', 'relation')]:
        kept = []
        for row in graph[key]:
            decision = reviewed.get(digest(graph_item(kind, row)))
            # Changed or newly introduced extraction is not silently certified by an old review.
            if not decision or decision['disposition'] != 'published':
                continue
            # Legacy identities did not bind entity types; v2 decisions bind all displayed properties.
            if decision.get('properties_sha256') != digest(row.get('properties', {})):
                continue
            new = copy.deepcopy(row)
            new['properties']['description'] = decision['display_description']
            new.update(review_status=decision['review_status'], review_origin='autonomous',
                       review_note=decision['reason'])
            kept.append(new)
        output[key] = kept
    visible = {r['id'] for r in output['nodes']}
    output['edges'] = [r for r in output['edges'] if r['source'] in visible and r['target'] in visible]
    if state.get('ocr_pages') and (store is not None or (Path(root) / 'data/catalog.sqlite').is_file()):
        from backend.source_state import valid_sources
        from backend.store import Store
        store = store or Store(Path(root) / 'data')
        rows = [source for row in output['nodes'] + output['edges'] for source in row.get('sources', [])]
        expected = {r['document_id']: r['source_sha256'] for r in state['ocr_pages']}
        active = {r['document_id'] for r in valid_sources(store, rows, expected=expected)}
        # A merged description bound to multiple sources cannot retain its certification
        # after one source disappears. Keep its frozen decision, hide the live item.
        def available(row):
            sources = row.get('sources', [])
            return bool(sources) and all(r['document_id'] in active for r in sources)
        output['nodes'] = [r for r in output['nodes'] if available(r)]
        visible = {r['id'] for r in output['nodes']}
        output['edges'] = [r for r in output['edges'] if available(r) and r['source'] in visible and r['target'] in visible]
    output['release_review'] = {'id': state['id'], 'raw_nodes_in_response': original_nodes,
                                'raw_edges_in_response': original_edges,
                                'published_nodes_in_response': len(output['nodes']),
                                'published_edges_in_response': len(output['edges']),
                                'label': '自主审核发布视图；不支持项留存于审计档案'}
    return output


def release_router(root):
    router = APIRouter(prefix='/api/release-review')

    @router.get('')
    def summary():
        data = release(root)
        if data is None:
            raise HTTPException(404, '交付审核记录未发布')
        summary = {k: v for k, v in data.items() if k not in ('graph_decisions', 'ocr_pages', 'legacy_records')}
        catalog = Path(root) / 'data/catalog.sqlite'
        current = {'state': 'unavailable', 'changed_documents': [], 'new_documents': []}
        if catalog.exists():
            expected = {p['document_id']: p['source_sha256'] for p in data['ocr_pages']}
            with sqlite3.connect(catalog.resolve().as_uri() + '?mode=ro', uri=True) as db:
                actual = dict(db.execute('SELECT id,sha256 FROM documents WHERE removed=0'))
            changed = sorted(key for key, sha in expected.items() if actual.get(key) != sha)
            added = sorted(set(actual) - set(expected))
            current = {'state': 'matched' if not changed and not added else 'changed',
                       'changed_documents': changed, 'new_documents': added,
                       'scope': '课件目录指纹；原文件与 OCR 内容完整性由发布校验命令检查'}
        summary['current_catalog'] = current
        return summary

    @router.get('/{section}')
    def records(section: str):
        data = release(root)
        if data is None or section not in ('graph_decisions', 'ocr_pages', 'legacy_records'):
            raise HTTPException(404, '记录不存在')
        return data[section]

    return router
