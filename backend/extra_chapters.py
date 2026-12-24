"""Read-only independently published chapter previews."""
import json
import re
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query

from backend.parsing import digest
from backend.release_review import reviewed_graph


def chapters_router(root, store):
    root = Path(root).resolve()
    router = APIRouter(prefix='/api/chapters')

    def catalog():
        path = root / 'data/course_chapters/active.json'
        return json.loads(path.read_text('utf-8'))['chapters'] if path.exists() else {}

    def read(key):
        row = catalog().get(key)
        if not row:
            raise HTTPException(404, '章节版本尚未发布')
        target = (root / row['folder']).resolve()
        if not target.is_relative_to(root / 'research/course_rounds'):
            raise HTTPException(409, '章节路径无效')
        path = target / 'preview.json'
        if digest(path) != row['preview_sha256']:
            raise HTTPException(409, '章节预览校验失败')
        docs = {d['id']: d['sha256'] for d in store.rows("SELECT id,sha256 FROM documents WHERE removed=0 AND status='parsed'")}
        if any(docs.get(key) != sha for key, sha in row['documents'].items()):
            raise HTTPException(409, '章节课件版本已变更')
        return row, json.loads(path.read_text('utf-8'))

    @router.get('')
    def chapters():
        return [{'key': key, **{k: value[k] for k in ('title', 'id', 'pages', 'nodes', 'edges')}} for key, value in catalog().items()]

    @router.get('/{key}/graph')
    def graph(key: str, label: str = Query('*', max_length=200), limit: int = Query(100, ge=1, le=300), include_noise: bool = False):
        _, data = read(key)
        footers = {r['id'] for r in data['nodes'] if re.fullmatch(r'page\s*\d+', r['id'], re.IGNORECASE)}
        if not include_noise:
            data = {**data, 'nodes': [r for r in data['nodes'] if r['id'] not in footers]}
        if label == '*':
            nodes = data['nodes'][:limit]
        else:
            matches = [r['id'] for r in data['nodes'] if label.casefold() in r['id'].casefold()]
            neighbors = {e['target'] for e in data['edges'] if e['source'] in matches} | {e['source'] for e in data['edges'] if e['target'] in matches}
            order = {key: i for i, key in enumerate(matches + sorted(neighbors - set(matches)))}
            nodes = sorted((r for r in data['nodes'] if r['id'] in order), key=lambda r: order[r['id']])[:limit]
        ids = {r['id'] for r in nodes}
        return reviewed_graph(root, {**data, 'footer_candidates': len(footers), 'nodes': nodes, 'edges': [e for e in data['edges'] if e['source'] in ids and e['target'] in ids]})

    return router
