"""Isolated stage-four plan, reusable seed, bounded model calls and durable batch journal."""

import copy
import json
import os
import shutil
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from .chunking import make_chunks
from .config import Settings
from .models import ModelUnavailable, Provider, operation_id
from .parsing import digest
from .pilot import graph_embedding
from .quality import fingerprint, graph_snapshot
from .rag import RAGService
from .store import now


def expansion_settings(base=None, *, enabled=False):
    s = copy.copy(base or Settings())
    proposal = json.loads((s.root / "research/stage4/expansion_plan.json").read_text("utf-8"))
    caps = proposal["caps"]
    s.kg_scope = json.loads((s.root / "config/kg_expansion.json").read_text("utf-8"))
    s.model_revision = "stage4-40-raw-v1"
    s.enabled = s.embed_enabled = s.kg_embedding_enabled = enabled
    s.llm_budget_id = "stage4-40-build-llm-v1"
    s.embed_budget_id = s.kg_embedding_budget_id = "stage4-40-build-bge-v1"
    s.max_calls, s.llm_input_cap, s.llm_output_cap, s.llm_usd_cap = (
        caps["llm_requests"],
        caps["input_tokens"],
        caps["output_tokens"],
        caps["usd"],
    )
    s.embed_max_calls = s.kg_embedding_max_calls = caps["embedding_requests"]
    s.kg_embedding_token_cap = caps["embedding_input_tokens"]
    s.llm_retries = s.embed_max_retries = 1
    s.embed_concurrency = 1
    s.llm_authorization = s.data_dir / "stage4_authorization.json"
    # The proposal freezes conservative prices; changes require a new hash and approval.
    price = proposal["price"]
    s.llm_input_price, s.llm_output_price, s.llm_cache_price = (
        price["input_usd_per_million"],
        price["output_usd_per_million"],
        price["cache_hit_usd_per_million"],
    )
    s.embed_price = 0
    return s


def chunks_for(s, store, doc_id):
    doc = store.document(doc_id)
    if doc["status"] != "parsed" or digest(Path(doc["path"])) != doc["sha256"]:
        raise ValueError("源文件发生变化或未解析；停止扩展")
    allowed = {p["page"] for p in s.kg_scope["pages"] if p["document_id"] == doc_id}
    if not allowed:
        raise ValueError("文档不在40页范围")
    pages = [p for p in store.pages(doc_id) if p["page"] in allowed]
    if {p["page"] for p in pages} != allowed:
        raise ValueError("候选页不完整")
    from lightrag.utils import sanitize_text_for_encoding

    chunks = make_chunks(doc_id, pages, s)
    for c in chunks:
        c["text"] = sanitize_text_for_encoding(c["text"])
    return pages, chunks


def plan(s, store):
    from lightrag.utils_pipeline import make_custom_chunk_id

    batches = []
    seed = Settings(root=s.root, data_dir=s.data_dir)
    seed_pages = {(p["document_id"], p["page"]) for p in seed.kg_scope["pages"]}
    for doc_id in sorted({p["document_id"] for p in s.kg_scope["pages"]}):
        _, chunks = chunks_for(s, store, doc_id)
        fresh = [
            c
            for c in chunks
            if not all((doc_id, p) in seed_pages for p in range(c["page_start"], c["page_end"] + 1))
        ]
        for start in range(0, len(fresh), 2):
            block = fresh[start : start + 2]
            ids = [make_custom_chunk_id(doc_id, c["text"]) for c in block]
            batches.append(
                {
                    "id": fingerprint([doc_id, ids])[:24],
                    "document_id": doc_id,
                    "pages": sorted({p for c in block for p in range(c["page_start"], c["page_end"] + 1)}),
                    "chunk_ids": ids,
                    "text_sha256": [fingerprint(c["text"]) for c in block],
                }
            )
    llm_caps = {
        "requests": s.max_calls,
        "input_tokens": s.llm_input_cap,
        "output_tokens": s.llm_output_cap,
        "cost": s.llm_usd_cap,
        "currency": "USD",
        "input_price": s.llm_input_price,
        "output_price": s.llm_output_price,
        "cache_hit_price": s.llm_cache_price,
    }
    files = [
        "backend/expansion.py",
        "backend/quality.py",
        "backend/llm.py",
        "backend/rag.py",
        "backend/models.py",
        "backend/pilot.py",
        "backend/embedding.py",
        "backend/budget.py",
        "backend/config.py",
        "backend/chunking.py",
        "scripts/expand_knowledge.py",
        "config/kg_expansion.json",
    ]
    core = s.root / ".venv/Lib/site-packages/lightrag"
    spec = {
        "index_id": s.index_id,
        "index_spec": s.index_spec,
        "llm_spec": s.llm_spec,
        "seed_index_id": seed.index_id,
        "seed_files": {
            str(p.relative_to(s.data_dir)): digest(p)
            for p in (s.data_dir / "indexes" / seed.index_id).rglob("*")
            if p.is_file()
        },
        "sources": [
            {
                "id": d,
                "sha256": store.document(d)["sha256"],
                "page_texts": {str(p["page"]): fingerprint(p["text"]) for p in chunks_for(s, store, d)[0]},
            }
            for d in sorted({p["document_id"] for p in s.kg_scope["pages"]})
        ],
        "batches": batches,
        "llm_caps": llm_caps,
        "llm_budget_id": s.llm_budget_id,
        "embedding_budget_id": s.embed_budget_id,
        "embedding_requests": s.embed_max_calls,
        "embedding_input_tokens": s.kg_embedding_token_cap,
        "embedding_cost_cny": s.embed_price,
        "code_hashes": {name: digest(s.root / name) for name in files},
        "core_hashes": {
            name: digest(core / name) for name in ["lightrag.py", "operate.py", "utils_pipeline.py"]
        },
        "actions": ["build"],
        "concurrency": 1,
        "max_http_retries": 1,
    }
    return {**spec, "plan_hash": fingerprint(spec)[:20]}


def authorize(s, store, action):
    current = plan(s, store)
    grant = json.loads(s.llm_authorization.read_text("utf-8")) if s.llm_authorization.exists() else {}
    if (
        grant.get("approved") is not True
        or grant.get("plan_hash") != current["plan_hash"]
        or grant.get("index_id") != s.index_id
        or grant.get("llm_spec") != s.llm_spec
        or grant.get("llm_caps") != current["llm_caps"]
        or action not in grant.get("actions", [])
    ):
        raise ModelUnavailable("第四阶段尚无匹配当前代码、40页来源及独立预算的授权；未发送模型请求")
    return current


class CachedBuildProvider(Provider):
    """Reuse successful real responses during recovery. Cache misses alone consume ledgers."""

    def __init__(self, settings, **kwargs):
        super().__init__(settings, **kwargs)
        self.cache = settings.data_dir / "stage4_build_cache.sqlite"
        with sqlite3.connect(self.cache) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS responses(key TEXT PRIMARY KEY,kind TEXT,value TEXT,created_at TEXT)"
            )

    def key(self, kind, payload):
        return fingerprint([self.settings.index_spec, kind, payload])

    def read(self, key):
        with sqlite3.connect(self.cache) as db:
            row = db.execute("SELECT value FROM responses WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def save(self, key, kind, value):
        with sqlite3.connect(self.cache) as db:
            db.execute(
                "INSERT OR IGNORE INTO responses VALUES (?,?,?,?)",
                (key, kind, json.dumps(value, ensure_ascii=False), now()),
            )

    async def llm(self, prompt, system_prompt=None, history_messages=None, **kwargs):
        if kwargs.get("stream"):
            raise ValueError("构图缓存仅支持非流式输出")
        # These are the only kwargs that DeepSeekClient.body maps into the actual request.
        options = {k: kwargs[k] for k in ("keyword_extraction", "response_format") if k in kwargs}
        key = self.key("llm", [prompt, system_prompt, history_messages or [], options])
        cached = self.read(key)
        if cached is not None:
            return cached
        value = await super().llm(prompt, system_prompt, history_messages, **kwargs)
        self.save(key, "llm", value)
        return value

    async def embed(self, texts, **kwargs):
        import numpy as np

        keys = [self.key("embedding", text) for text in texts]
        unique = dict(zip(keys, texts))
        known = {key: self.read(key) for key in unique}
        missing = [key for key, value in known.items() if value is None]
        if missing:
            fresh = await super().embed([unique[key] for key in missing], **kwargs)
            for key, vector in zip(missing, fresh):
                known[key] = vector.tolist()
                self.save(key, "embedding", known[key])
        values = [known[key] for key in keys]
        return np.asarray(values, dtype=np.float32)


class ExpansionService(RAGService):
    def __init__(self, settings, store, provider=None, *, build_cache=False):
        factory = CachedBuildProvider if build_cache else Provider
        super().__init__(
            settings,
            store,
            provider=provider or factory(settings, embedding_client=graph_embedding(settings)),
        )
        self.testing = False

    def authorize(self, action):
        return authorize(self.s, self.store, action)

    def prepared_chunks(self, doc_id):
        return chunks_for(self.s, self.store, doc_id)


def seed_workspace(s, store):
    """Local copy only. Never writes a file below the original source index."""
    seed = Settings(root=s.root, data_dir=s.data_dir)
    for field in (
        "embedding_spec",
        "llm_spec",
        "strategy",
        "chunk_tokens",
        "overlap",
        "normalization",
        "parser",
        "terms_hash",
    ):
        if s.index_spec[field] != seed.index_spec[field]:
            raise ValueError("种子不兼容：" + field)
    source = s.data_dir / "indexes" / seed.index_id / seed.index_id
    target = s.data_dir / "indexes" / s.index_id
    if target.resolve() == source.parent.resolve():
        raise ValueError("扩展索引必须独立")
    manifest = target / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text("utf-8")) != s.index_spec:
        raise ValueError("目标目录已有不同配置")
    marker = target / "seed.json"
    if marker.exists():
        return json.loads(marker.read_text("utf-8"))
    # Fail rather than overwrite a partially copied workspace. A fresh version can be chosen.
    if (target / s.index_id).exists():
        raise ValueError("检测到未确认的种子拷贝，需人工检查；不会覆盖")
    target.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target / s.index_id)
    manifest.write_text(json.dumps(s.index_spec, ensure_ascii=False, indent=2), "utf-8")
    with store.connect() as db:
        db.execute(
            """INSERT INTO chunk_sources SELECT ?,chunk_id,document_id,page_start,page_end,title,text
            FROM chunk_sources WHERE index_id=?""",
            (s.index_id, seed.index_id),
        )
    result = {
        "seed_index_id": seed.index_id,
        "target_index_id": s.index_id,
        "seed_pages": 5,
        "files": {p.name: digest(p) for p in source.iterdir() if p.is_file()},
        "created_at": now(),
        "status": "seed_only_not_40_pages_ready",
    }
    marker.write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    return result


class BatchJournal:
    def __init__(self, path, index_id):
        self.path, self.index_id = path, index_id
        with sqlite3.connect(path) as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS batches(index_id TEXT,id TEXT,status TEXT,result TEXT,updated_at TEXT,PRIMARY KEY(index_id,id))"
            )
            db.execute("CREATE TABLE IF NOT EXISTS writers(index_id TEXT PRIMARY KEY,pid INTEGER)")

    @contextmanager
    def writer(self):
        import psutil

        with sqlite3.connect(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT pid FROM writers WHERE index_id=?", (self.index_id,)).fetchone()
            if row and psutil.pid_exists(row[0]):
                raise ModelUnavailable("已有扩展构图进程，最大写入并发为1")
            db.execute("INSERT OR REPLACE INTO writers VALUES (?,?)", (self.index_id, os.getpid()))
        try:
            yield
        finally:
            with sqlite3.connect(self.path) as db:
                db.execute("DELETE FROM writers WHERE index_id=? AND pid=?", (self.index_id, os.getpid()))

    def get(self, ident):
        with sqlite3.connect(self.path) as db:
            row = db.execute(
                "SELECT status,result FROM batches WHERE index_id=? AND id=?", (self.index_id, ident)
            ).fetchone()
        return {"status": row[0], "result": json.loads(row[1])} if row else None

    def save(self, ident, status, result):
        with sqlite3.connect(self.path) as db:
            db.execute(
                "INSERT OR REPLACE INTO batches VALUES (?,?,?,?,?)",
                (self.index_id, ident, status, json.dumps(result, ensure_ascii=False), now()),
            )


async def build(s, store, *, resume_failed=False, stop_after=None):
    authorize(s, store, "build")
    journal = BatchJournal(s.data_dir / "stage4_batches.sqlite", s.index_id)
    with journal.writer():
        return await _build(s, store, journal, resume_failed=resume_failed, stop_after=stop_after)


async def _build(s, store, journal, *, resume_failed=False, stop_after=None):
    from lightrag.utils_pipeline import make_custom_chunk_id

    current = authorize(s, store, "build")
    seed_workspace(s, store)
    service = ExpansionService(s, store, build_cache=True)
    processed = 0
    try:
        service.provider.require()
        for batch in current["batches"]:
            if (s.data_dir / "stage4.stop").exists():
                return {"status": "stopped_by_local_flag", "completed_batches_this_run": processed}
            state = journal.get(batch["id"])
            if state and state["status"] == "complete":
                continue
            if state and not resume_failed:
                raise ValueError("发现中断/失败批次；先检查日志，再显式 --resume-failed 重试同一操作")
            authorize(s, store, "build")
            start = time.perf_counter()
            op = "stage4-build-" + batch["id"]
            operation_id.set(op)
            journal.save(
                batch["id"],
                "running",
                {"operation_id": op, "plan_hash": current["plan_hash"], "pid": os.getpid()},
            )
            try:
                rag = await service.get()
                pages, chunks = chunks_for(s, store, batch["document_id"])

                selected = [
                    c
                    for c in chunks
                    if make_custom_chunk_id(batch["document_id"], c["text"]) in batch["chunk_ids"]
                ]
                await rag.ainsert_custom_chunks(
                    "\n\n".join(p["text"] for p in pages),
                    [c["text"] for c in selected],
                    doc_id=batch["document_id"],
                )
                with store.connect() as db:
                    for c in selected:
                        db.execute(
                            "INSERT OR REPLACE INTO chunk_sources VALUES (?,?,?,?,?,?,?)",
                            (
                                s.index_id,
                                make_custom_chunk_id(batch["document_id"], c["text"]),
                                batch["document_id"],
                                c["page_start"],
                                c["page_end"],
                                c["title"],
                                c["text"],
                            ),
                        )
                quality = await service.quality()
                if (
                    quality["invalid_relationships"]
                    or quality["traceable_entities"] != quality["entities"]
                    or quality["traceable_relationships"] != quality["relationships"]
                ):
                    raise ValueError("批次来源或结构检查失败，停止后续调用")
                journal.save(
                    batch["id"],
                    "complete",
                    {
                        "elapsed_s": time.perf_counter() - start,
                        "usage": service.provider.usage(op),
                        "quality": {k: v for k, v in quality.items() if k not in ("nodes", "edges")},
                        "operation_id": op,
                    },
                )
                processed += 1
                if stop_after and processed >= stop_after:
                    return {"status": "checkpoint", "completed_batches_this_run": processed}
            except BaseException as exc:
                journal.save(
                    batch["id"],
                    "failed",
                    {"error": type(exc).__name__, "message": str(exc), "usage": service.provider.usage(op)},
                )
                raise
        # A document becomes ready only after every expected chunk is durably mapped.
        for doc_id in sorted({p["document_id"] for p in s.kg_scope["pages"]}):
            _, chunks = chunks_for(s, store, doc_id)
            expected = {make_custom_chunk_id(doc_id, c["text"]) for c in chunks}
            actual = {
                r["chunk_id"]
                for r in store.rows(
                    "SELECT chunk_id FROM chunk_sources WHERE index_id=? AND document_id=?",
                    (s.index_id, doc_id),
                )
            }
            if expected != actual:
                raise ValueError("完整范围校验失败")
            store.execute(
                """INSERT OR REPLACE INTO index_documents(index_id,document_id,status,completed,total,error,updated_at,owner_pid)
                VALUES (?,?,'ready',?,?,NULL,?,?)""",
                (s.index_id, doc_id, len(expected), len(expected), now(), os.getpid()),
            )
    finally:
        await service.close()
    verifier = ExpansionService(s, store)
    try:
        await verifier.get(read_only=True)
        verified = await verifier.quality()
        if (
            verified["invalid_relationships"]
            or verified["traceable_entities"] != verified["entities"]
            or verified["traceable_relationships"] != verified["relationships"]
        ):
            raise ValueError("重载来源校验失败")
    finally:
        await verifier.close()
    reloaded = graph_snapshot(s, store)
    result = {
        "status": "built_and_reloaded",
        "plan_hash": current["plan_hash"],
        "index_id": s.index_id,
        "snapshot": reloaded["snapshot"],
        "entities": sum(i["kind"] == "entity" for i in reloaded["items"]),
        "relations": sum(i["kind"] == "relation" for i in reloaded["items"]),
        "official_reload_verified": True,
        "completed_at": now(),
    }
    (s.root / "research/stage4/real_build_result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), "utf-8"
    )
    return result
