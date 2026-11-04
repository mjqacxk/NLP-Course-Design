"""Small, isolated text-vector index. This does not construct a LightRAG graph."""

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from nano_vectordb import NanoVectorDB

from .chunking import make_chunks
from .context import operation_id
from .embedding import EmbeddingClient, ModelUnavailable
from .parsing import digest
from .store import now


def identity(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf-8")
    temporary.replace(path)


class SemanticService:
    def __init__(self, settings, store, client=None, *, testing=False):
        self.s, self.store = settings, store
        self.client = client or EmbeddingClient(settings)
        self.testing = testing
        self.base = settings.data_dir / "semantic_indexes" / identity(settings.embedding_spec)

    def prepare(self, scope):
        if not self.testing and not 5 <= len(scope["pages"]) <= 10:
            raise ValueError("本阶段只允许 5–10 页试点，不能索引全部课程")
        from lightrag.utils import sanitize_text_for_encoding
        from lightrag.utils_pipeline import make_custom_chunk_id

        chunks, seen = [], set()
        for item in scope["pages"]:
            key = (item["document_id"], item["page"])
            if key in seen:
                raise ValueError("试点页重复")
            seen.add(key)
            doc = self.store.document(item["document_id"])
            if doc["status"] != "parsed" or digest(Path(doc["path"])) != doc["sha256"]:
                raise ValueError("试点来源未解析或源文件已变更")
            pages = [p for p in self.store.pages(doc["id"]) if p["page"] == item["page"]]
            if not pages or not pages[0]["text"].strip():
                raise ValueError("试点页没有可用 OCR 文本")
            for chunk in make_chunks(doc["id"], pages, self.s):
                text = sanitize_text_for_encoding(chunk["text"])
                printed = json.loads(pages[0]["metadata"]).get("printed_slide_number")
                chunks.append(
                    {
                        **chunk,
                        "text": text,
                        "__id__": make_custom_chunk_id(doc["id"], text),
                        "name": doc["name"],
                        "document_sha256": doc["sha256"],
                        "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
                        "printed_slide_number": printed,
                        "url": f"/api/documents/{doc['id']}/file#page={chunk['page_start']}",
                    }
                )
        if len({c["__id__"] for c in chunks}) != len(chunks):
            raise ValueError("Chunk ID 重复，拒绝写入")
        return chunks

    def index_spec(self, scope, chunks):
        return {
            "type": "text_vector_only",
            "embedding": self.s.embedding_spec,
            "scope_id": scope["id"],
            "scope_pages": scope["pages"],
            "chunk_strategy": self.s.strategy,
            "chunk_tokens": self.s.chunk_tokens,
            "overlap": self.s.overlap,
            "normalization": self.s.normalize,
            "chunks": [
                {
                    k: c[k]
                    for k in (
                        "__id__",
                        "document_id",
                        "document_sha256",
                        "page_start",
                        "page_end",
                        "text_sha256",
                    )
                }
                for c in chunks
            ],
        }

    def plan(self, scope):
        chunks = self.prepare(scope)
        counts = [self.client.count_tokens(c["text"]) for c in chunks]
        if any(n > self.s.embed_token_limit for n in counts):
            raise ValueError("试点 Chunk 超出 BGE-M3 token 上限")
        spec = self.index_spec(scope, chunks)
        return {
            "page_count": len(scope["pages"]),
            "chunk_count": len(chunks),
            "local_tokens": sum(counts),
            "max_chunk_tokens": max(counts),
            "spec": spec,
            "index_id": identity(spec),
            "batch_size": self.s.embed_batch_size,
            "mode": self.s.embed_mode,
        }

    def save_vectors(self, db, path):
        temporary = path.with_name("vectors.tmp.json")
        db.storage_file = str(temporary)
        db.save()
        temporary.replace(path)
        db.storage_file = str(path)

    async def build(self, scope, *, resume=False):
        if self.s.embed_mode != "real" and not self.testing:
            raise ModelUnavailable("生产索引仅接受 real Embedding，禁止用 Mock 标记真实索引")
        self.client.require()
        plan = self.plan(scope)
        target = self.base / plan["index_id"]
        target.mkdir(parents=True, exist_ok=True)
        path = target / "manifest.json"
        previous = json.loads(path.read_text("utf-8")) if path.exists() else None
        if previous:
            if previous["spec"] != plan["spec"]:
                raise ValueError("索引模型或处理配置不一致")
            if previous["status"] == "ready":
                self.load(target)
                return {**previous, "reused": True}
            if not resume:
                raise ModelUnavailable("已有未完成试点，未自动重复构建；检查报告后显式使用 --resume")
        manifest = {
            "index_id": plan["index_id"],
            "spec": plan["spec"],
            "status": "building",
            "created_at": previous["created_at"] if previous else now(),
            "page_count": plan["page_count"],
            "chunk_count": plan["chunk_count"],
            "completed": 0,
        }
        atomic_json(path, manifest)
        operation_id.set("semantic-index-" + plan["index_id"])
        started = time.perf_counter()
        event_start = len(self.client.events)
        try:
            vector_path = target / "vectors.json"
            db = NanoVectorDB(self.s.embed_dim, storage_file=str(vector_path))
            chunks = self.prepare(scope)
            existing = {r["__id__"] for r in db.get([c["__id__"] for c in chunks])}
            pending = [c for c in chunks if c["__id__"] not in existing]
            for start in range(0, len(pending), self.s.embed_batch_size):
                batch = pending[start : start + self.s.embed_batch_size]
                vectors = await self.client.embed([c["text"] for c in batch])
                db.upsert([{**c, "__vector__": vector} for c, vector in zip(batch, vectors)])
                self.save_vectors(db, vector_path)
                manifest["completed"] = len(db)
                atomic_json(path, manifest)
            if len(db) != len(chunks):
                raise ValueError("持久化向量数量不匹配")
            manifest.update(
                {
                    "status": "ready",
                    "dimension": self.s.embed_dim,
                    "completed": len(db),
                    "elapsed_s": time.perf_counter() - started,
                    "vector_file_sha256": digest(vector_path),
                    "events": self.client.events[event_start:],
                    "reused": False,
                }
            )
            atomic_json(path, manifest)
            self.load(target)
            return manifest
        except BaseException as exc:
            manifest.update(
                {
                    "status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                    "error": type(exc).__name__,
                    "elapsed_s": time.perf_counter() - started,
                }
            )
            atomic_json(path, manifest)
            raise

    def load(self, target):
        manifest = json.loads((target / "manifest.json").read_text("utf-8"))
        if manifest["spec"]["embedding"] != self.s.embedding_spec:
            raise ValueError("索引模型、维度或语义空间不匹配，不能复用")
        if manifest["status"] != "ready":
            raise ModelUnavailable("语义索引未构建完成")
        vector_path = target / "vectors.json"
        if digest(vector_path) != manifest["vector_file_sha256"]:
            raise ValueError("向量文件完整性不匹配")
        db = NanoVectorDB(self.s.embed_dim, storage_file=str(vector_path))
        if len(db) != manifest["chunk_count"]:
            raise ValueError("向量数量与索引清单不匹配")
        return db, manifest

    def active(self):
        candidates = sorted(self.base.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in candidates:
            manifest = json.loads(path.read_text("utf-8"))
            if manifest.get("status") == "ready" and manifest["spec"]["embedding"] == self.s.embedding_spec:
                return path.parent
        raise ModelUnavailable("当前 BGE-M3 模型配置下尚未建立真实语义索引，请先运行小规模试点")

    def validate_sources(self, manifest):
        checked = set()
        for chunk in manifest["spec"]["chunks"]:
            doc_id = chunk["document_id"]
            if doc_id in checked:
                continue
            checked.add(doc_id)
            doc = self.store.document(doc_id)
            if doc["status"] != "parsed" or digest(Path(doc["path"])) != chunk["document_sha256"]:
                raise ModelUnavailable("语义索引来源已移除或变更，请选择新版本索引")

    def retrieve(self, vector, limit=5, target=None):
        db, manifest = self.load(target or self.active())
        self.validate_sources(manifest)
        results = db.query(np.asarray(vector), top_k=limit)
        return [
            {
                **{k: v for k, v in row.items() if not k.startswith("__")},
                "chunk_id": row["__id__"],
                "score": float(row["__metrics__"]),
                "score_type": "cosine_similarity",
                "index_id": manifest["index_id"],
                "embedding_model": self.s.embed_model,
            }
            for row in results
        ]

    async def search(self, query, limit=5):
        target = self.active()
        _, manifest = self.load(target)
        self.validate_sources(manifest)
        operation_id.set("semantic-query-" + hashlib.sha256(query.encode()).hexdigest()[:16])
        vector = (await self.client.embed(query))[0]
        return self.retrieve(vector, limit, target)

    def status(self):
        connection_path = self.s.data_dir / "embedding_connection.json"
        connection = json.loads(connection_path.read_text("utf-8")) if connection_path.exists() else {}
        verified = connection.get("spec") == self.s.embedding_spec and connection.get("status") == "connected"
        index = None
        try:
            target = self.active()
            _, manifest = self.load(target)
            self.validate_sources(manifest)
            index = {
                "state": "ready",
                "id": manifest["index_id"],
                "pages": manifest["page_count"],
                "chunks": manifest["chunk_count"],
                "dimension": manifest["dimension"],
            }
        except (ModelUnavailable, ValueError, KeyError):
            pass
        return {
            "embedding": {
                "provider": self.s.embed_provider,
                "model": self.s.embed_model,
                "mode": self.s.embed_mode,
                "configured": not self.s.embedding_missing,
                "calls_enabled": self.s.embed_enabled,
                "connected": verified,
                "checked_at": connection.get("checked_at") if verified else None,
                "missing": self.s.embedding_missing,
                "dimension": self.s.embed_dim,
            },
            "index": index or {"state": "not_built"},
            "budget": self.client.budget(),
            "semantic_search_available": self.s.embedding_ready and index is not None,
        }
