import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .parsing import digest, parse, tokenize


def now():
    return datetime.now(timezone.utc).isoformat()


class Store:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        data_dir.mkdir(parents=True, exist_ok=True)
        self.path = data_dir / "catalog.sqlite"
        with self.connect() as db:
            db.executescript("""
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS documents (
              id TEXT PRIMARY KEY, name TEXT, path TEXT, sha256 TEXT UNIQUE,
              size INTEGER, format TEXT, status TEXT, page_count INTEGER DEFAULT 0,
              error TEXT, created_at TEXT, updated_at TEXT, aliases TEXT DEFAULT '[]',
              removed INTEGER DEFAULT 0);
            CREATE TABLE IF NOT EXISTS pages (
              document_id TEXT, page INTEGER, title TEXT, text TEXT, metadata TEXT,
              PRIMARY KEY(document_id,page));
            CREATE VIRTUAL TABLE IF NOT EXISTS pages_fts USING fts5(document_id UNINDEXED,
              page UNINDEXED, tokens, tokenize='unicode61');
            CREATE TABLE IF NOT EXISTS index_documents (
              index_id TEXT, document_id TEXT, status TEXT, completed INTEGER DEFAULT 0,
              total INTEGER DEFAULT 0, error TEXT, updated_at TEXT,
              PRIMARY KEY(index_id, document_id));
            CREATE TABLE IF NOT EXISTS chunk_sources (
              index_id TEXT, chunk_id TEXT, document_id TEXT, page_start INTEGER,
              page_end INTEGER, title TEXT, text TEXT,
              PRIMARY KEY(index_id,chunk_id));
            CREATE TABLE IF NOT EXISTS conversations (
              id TEXT PRIMARY KEY, title TEXT, created_at TEXT);
            CREATE TABLE IF NOT EXISTS messages (
              id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT,
              role TEXT, content TEXT, metadata TEXT, created_at TEXT);
            """)
            for table in ("documents", "index_documents"):
                fields = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
                if "owner_pid" not in fields:
                    db.execute(f"ALTER TABLE {table} ADD COLUMN owner_pid INTEGER")

    def recover_interrupted(self):
        import psutil
        for table, state in (("documents", "parsing"), ("index_documents", "indexing")):
            for row in self.rows(f"SELECT rowid AS record_id,owner_pid FROM {table} WHERE status=?", (state,)):
                if not row["owner_pid"] or not psutil.pid_exists(row["owner_pid"]):
                    self.execute(f"UPDATE {table} SET status='interrupted' WHERE rowid=?", (row["record_id"],))

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def rows(self, sql, values=()):
        with self.connect() as db:
            return [dict(r) for r in db.execute(sql, values)]

    def execute(self, sql, values=()):
        with self.connect() as db:
            db.execute(sql, values)

    def register(self, path: Path):
        sha = digest(path)
        # A user-edited source path cannot keep serving old extracted content.
        with self.connect() as db:
            changed = [r[0] for r in db.execute("SELECT id FROM documents WHERE path=? AND sha256!=?",
                                               (str(path.resolve()), sha))]
            for old_id in changed:
                db.execute("UPDATE documents SET status='source_changed',updated_at=? WHERE id=?", (now(), old_id))
                db.execute("UPDATE index_documents SET status='stale' WHERE document_id=? AND status!='removed'", (old_id,))
        old = self.rows("SELECT * FROM documents WHERE sha256=?", (sha,))
        if old:
            doc = old[0]
            aliases = json.loads(doc["aliases"])
            if str(path.resolve()) != doc["path"] and str(path.resolve()) not in aliases:
                aliases.append(str(path.resolve()))
            self.execute("UPDATE documents SET aliases=?,removed=0 WHERE id=?",
                         (json.dumps(aliases, ensure_ascii=False), doc["id"]))
            return {**doc, "duplicate": True}
        doc_id = sha[:24]
        self.execute("""INSERT INTO documents
          (id,name,path,sha256,size,format,status,created_at,updated_at)
          VALUES (?,?,?,?,?,?,'uploaded',?,?)""",
                     (doc_id, path.name, str(path.resolve()), sha, path.stat().st_size,
                      path.suffix.lower(), now(), now()))
        return self.document(doc_id)

    def document(self, doc_id):
        result = self.rows("SELECT * FROM documents WHERE id=? AND removed=0", (doc_id,))
        if not result:
            raise KeyError(doc_id)
        return result[0]

    def parse_document(self, doc_id):
        doc = self.document(doc_id)
        if digest(Path(doc["path"])) != doc["sha256"]:
            raise ValueError("源文件内容已更改，请作为新版本导入")
        self.execute("UPDATE documents SET status='parsing',error=NULL,owner_pid=? WHERE id=?", (os.getpid(), doc_id))
        try:
            pages = parse(Path(doc["path"]), self.data_dir / "ocr_cache")
            if not any(p["text"].strip() for p in pages):
                raise ValueError("未提取到可用文字，请检查 OCR 或文档内容")
            with self.connect() as db:
                db.execute("DELETE FROM pages WHERE document_id=?", (doc_id,))
                db.execute("DELETE FROM pages_fts WHERE document_id=?", (doc_id,))
                for page in pages:
                    metadata = {k: v for k, v in page.items() if k not in {"text", "title", "page"}}
                    db.execute("INSERT INTO pages VALUES (?,?,?,?,?)", (doc_id, page["page"],
                               page["title"], page["text"], json.dumps(metadata, ensure_ascii=False)))
                    db.execute("INSERT INTO pages_fts VALUES (?,?,?)",
                               (doc_id, page["page"], " ".join(tokenize(page["text"]))))
                db.execute("UPDATE documents SET status='parsed',page_count=?,error=NULL,updated_at=? WHERE id=?",
                           (len(pages), now(), doc_id))
            target = self.data_dir / "parsed"
            target.mkdir(exist_ok=True)
            (target / f"{doc_id}.json").write_text(json.dumps(pages, ensure_ascii=False, indent=2), "utf-8")
            return pages
        except Exception as exc:
            self.execute("UPDATE documents SET status='failed',error=?,updated_at=? WHERE id=?",
                         (str(exc), now(), doc_id))
            raise

    def pages(self, doc_id):
        return self.rows("SELECT * FROM pages WHERE document_id=? ORDER BY page", (doc_id,))

    def search(self, query, limit=8, doc_id=None):
        tokens = list(dict.fromkeys(tokenize(query)))[:40]
        if not tokens:
            return []
        expression = " OR ".join('"' + t.replace('"', '""') + '"' for t in tokens)
        results = self.rows("""SELECT p.document_id,p.page,p.title,p.text,d.name,bm25(pages_fts) score
          FROM pages_fts JOIN pages p ON p.document_id=pages_fts.document_id
            AND p.page=pages_fts.page JOIN documents d ON d.id=p.document_id
          WHERE pages_fts MATCH ? AND d.removed=0 AND d.status!='source_changed' AND (? IS NULL OR d.id=?)
          ORDER BY score LIMIT ?""", (expression, doc_id, doc_id, limit))
        for r in results:
            r["url"] = f"/api/documents/{r['document_id']}/file#page={r['page']}"
            r["preview_url"] = f"/api/documents/{r['document_id']}/pages/{r['page']}/image"
        return results

