"""Version-bound visual notes, kept separate from original OCR."""
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from backend.parsing import digest


def page_notes_router(root, store):
    router = APIRouter()

    @router.get('/api/documents/{ident}/pages/{page}/visual-note')
    def note(ident: str, page: int):
        rows = store.rows('SELECT * FROM documents WHERE id=?', (ident,))
        if not rows:
            raise HTTPException(404, '文档不存在')
        doc = rows[0]
        path = Path(root) / 'data/page_notes' / (doc['id'] + '-' + str(page) + '.json')
        if not path.exists():
            return {'available': False}
        data = json.loads(path.read_text('utf-8'))
        if doc['removed'] or not Path(doc['path']).is_file() or data['document_sha256'] != doc['sha256'] or digest(Path(doc['path'])) != data['document_sha256']:
            raise HTTPException(409, '原图核对记录的课件版本已变更')
        return {'available': True, **data}
    return router
