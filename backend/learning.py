"""Persistent learning history and version-bound source bookmarks."""
import json

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from backend.source_focus import text_hash
from backend.store import now
from research.paper_protocol import content_hash


class Title(BaseModel):
    title: str = Field(min_length=1, max_length=100)


class Bookmark(BaseModel):
    document_id: str = Field(max_length=100)
    page_start: int = Field(ge=1)
    document_sha256: str | None = Field(default=None, pattern='^[a-f0-9]{64}$')
    ocr_sha256: str | None = Field(default=None, pattern='^[a-f0-9]{64}$')
    excerpt: str | None = Field(default=None, max_length=500)
    note: str = Field(default='', max_length=2000)


def learning_router(store):
    router = APIRouter(prefix='/api/learning')
    store.execute('CREATE TABLE IF NOT EXISTS learning_bookmarks(id TEXT PRIMARY KEY,source TEXT,note TEXT,created_at TEXT)')

    @router.get('/history')
    def history(q: str = Query('', max_length=200)):
        return store.rows('SELECT c.*,(SELECT count(*) FROM messages m WHERE m.conversation_id=c.id) AS messages '
                          'FROM conversations c WHERE c.title LIKE ? OR EXISTS '
                          '(SELECT 1 FROM messages m WHERE m.conversation_id=c.id AND m.content LIKE ?) '
                          'ORDER BY c.created_at DESC LIMIT 200', ('%' + q + '%', '%' + q + '%'))

    @router.patch('/history/{ident}')
    def rename(ident: str, body: Title):
        if not body.title.strip():
            raise HTTPException(422, '标题不能为空')
        if not store.rows('SELECT id FROM conversations WHERE id=?', (ident,)):
            raise HTTPException(404, '对话不存在')
        store.execute('UPDATE conversations SET title=? WHERE id=?', (body.title.strip(), ident))
        return {'id': ident, 'title': body.title.strip()}

    @router.get('/history/{ident}/export')
    def export(ident: str):
        rows = store.rows('SELECT * FROM conversations WHERE id=?', (ident,))
        if not rows:
            raise HTTPException(404, '对话不存在')
        messages = store.rows('SELECT role,content,metadata,created_at FROM messages WHERE conversation_id=? ORDER BY id', (ident,))
        for message in messages:
            message['metadata'] = json.loads(message['metadata'])
        return {'conversation': rows[0], 'messages': messages, 'exported_at': now()}

    @router.post('/bookmarks')
    def bookmark(body: Bookmark):
        docs = store.rows('SELECT * FROM documents WHERE id=? AND removed=0', (body.document_id,))
        pages = store.rows('SELECT * FROM pages WHERE document_id=? AND page=?', (body.document_id, body.page_start))
        if not docs or not pages:
            raise HTTPException(404, '来源页不可用')
        doc, page = docs[0], pages[0]
        ocr_hash = text_hash(page['text'])
        if body.document_sha256 and body.document_sha256 != doc['sha256'] or body.ocr_sha256 and body.ocr_sha256 != ocr_hash:
            raise HTTPException(409, '资料版本已变更，请重新检索后收藏')
        source = {'document_id': doc['id'], 'document_sha256': doc['sha256'], 'ocr_sha256': ocr_hash,
                  'name': doc['name'], 'page_start': body.page_start, 'page_end': body.page_start,
                  'title': page['title'], 'text': page['text'], 'excerpt': body.excerpt,
                  'url': f"/api/documents/{doc['id']}/file#page={body.page_start}"}
        ident = content_hash([doc['sha256'], body.page_start, ocr_hash, body.excerpt])[:24]
        store.execute('INSERT INTO learning_bookmarks VALUES (?,?,?,?) ON CONFLICT(id) DO UPDATE SET note=excluded.note',
                      (ident, json.dumps(source, ensure_ascii=False), body.note, now()))
        return {'id': ident, 'source': source, 'note': body.note}

    @router.get('/bookmarks')
    def bookmarks():
        rows = store.rows('SELECT * FROM learning_bookmarks ORDER BY created_at DESC')
        for row in rows:
            row['source'] = json.loads(row['source'])
            source = row['source']
            page = store.rows('SELECT p.text,d.sha256,d.removed FROM pages p JOIN documents d ON d.id=p.document_id '
                              'WHERE p.document_id=? AND p.page=?', (source['document_id'], source['page_start']))
            row['stale'] = not page or bool(page[0]['removed']) or page[0]['sha256'] != source['document_sha256'] or text_hash(page[0]['text']) != source['ocr_sha256']
        return rows

    return router
