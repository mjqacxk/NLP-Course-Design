"""Same-chunk text baselines. Reuses verified graph Chunk vectors without model calls."""

import json
import re
import shutil
import sqlite3
import unicodedata

import numpy as np
import tiktoken
from nano_vectordb import NanoVectorDB

from .parsing import digest
from .quality import fingerprint

TEXT_METHODS = ("bm25", "bge", "hybrid_text")
TOKENIZER = "nfkc-lower-english-han-unigram-bigram-v1"


def tokens(text):
    text = unicodedata.normalize("NFKC", re.sub(r"\[SOURCE[^\]]*\]", "", text)).lower()
    out = re.findall(r"[a-z0-9][a-z0-9_-]*", text)
    for sequence in re.findall(r"[\u4e00-\u9fff]+", text):
        out.extend(sequence)
        out.extend(sequence[i : i + 2] for i in range(len(sequence) - 1))
    return out


def rrf(lexical, dense, k=60):
    scores = {}
    for ranked in [lexical, dense]:
        for rank, ident in enumerate(dict.fromkeys(ranked), 1):
            scores[ident] = scores.get(ident, 0) + 0.5 / (k + rank)
    return sorted(scores, key=lambda ident: (-scores[ident], ident))


def pack_chunks(chunks, budget, limit=8):
    """Keep whole evidence chunks; no hidden partial quote is counted as delivered."""
    encoder = tiktoken.get_encoding("cl100k_base")
    selected, used, skipped = [], 0, []
    for chunk in chunks:
        text = chunk.get("text", chunk.get("content", ""))
        n = len(encoder.encode("\n\n".join([c["text"] for c in selected] + [text]), disallowed_special=()))
        if len(selected) >= limit or n > budget:
            skipped.append(chunk.get("chunk_id", ""))
            continue
        selected.append({**chunk, "text": text})
        used = n
    return selected, {"context_tokens": used, "budget": budget, "skipped_chunk_ids": skipped}


class TextBaseline:
    def __init__(self, folder):
        self.folder = folder
        self.manifest = json.loads((folder / "manifest.json").read_text("utf-8"))
        for name, checksum in self.manifest["files"].items():
            if digest(folder / name) != checksum:
                raise ValueError("文本基线文件哈希不一致")
        self.rows = json.loads((folder / "corpus.json").read_text("utf-8"))
        self.by_id = {r["chunk_id"]: r for r in self.rows}
        self.vectors = NanoVectorDB(self.manifest["dimension"], storage_file=str(folder / "vectors.json"))

    @classmethod
    def build(cls, settings, store, *, allow_build=True):
        index = settings.data_dir / "indexes" / settings.index_id / settings.index_id
        vector_file = index / "vdb_chunks.json"
        payload = json.loads(vector_file.read_text("utf-8"))
        rows = store.rows(
            """SELECT c.*,d.name,d.sha256 source_sha256 FROM chunk_sources c
            JOIN documents d ON c.document_id=d.id WHERE c.index_id=? ORDER BY c.chunk_id""",
            (settings.index_id,),
        )
        vector_rows = {r["__id__"]: r for r in payload["data"]}
        if {r["chunk_id"] for r in rows} != set(vector_rows) or not rows:
            raise ValueError("文本与图谱Chunk范围不一致")
        for row in rows:
            if row["text"] != vector_rows[row["chunk_id"]]["content"]:
                raise ValueError("图谱向量对应文本与来源表不一致")
            row["url"] = f"/api/documents/{row['document_id']}/file#page={row['page_start']}"
        pages = {(r["document_id"], p) for r in rows for p in range(r["page_start"], r["page_end"] + 1)}
        if pages != {(p["document_id"], p["page"]) for p in settings.kg_scope["pages"]}:
            raise ValueError("基线覆盖范围必须与图谱完全相同")
        spec = {
            "index_id": settings.index_id,
            "corpus_sha256": fingerprint(rows),
            "source_vector_sha256": digest(vector_file),
            "embedding": settings.embedding_spec,
            "tokenizer": TOKENIZER,
            "fusion": {"method": "RRF", "k": 60, "weights": [0.5, 0.5]},
            "candidate_k": 40,
            "scope_sha256": fingerprint(sorted(pages)),
        }
        identity = fingerprint(spec)[:20]
        folder = settings.data_dir / "text_indexes" / identity
        if (folder / "manifest.json").exists():
            return cls(folder)
        if not allow_build:
            raise ValueError("文本基线派生索引尚未就绪")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "corpus.json").write_text(json.dumps(rows, ensure_ascii=False), "utf-8")
        shutil.copyfile(vector_file, folder / "vectors.json")
        with sqlite3.connect(folder / "lexical.sqlite") as db:
            db.execute(
                "CREATE VIRTUAL TABLE chunks USING fts5(chunk_id UNINDEXED,terms,tokenize='unicode61')"
            )
            db.executemany(
                "INSERT INTO chunks VALUES (?,?)",
                [(r["chunk_id"], " ".join(tokens(r["text"]))) for r in rows],
            )
        manifest = {
            "id": identity,
            "spec": spec,
            "dimension": payload["embedding_dim"],
            "chunks": len(rows),
            "pages": len(pages),
            "model_calls": 0,
            "vector_origin": "exact copy of existing official Chunk vectors",
            "files": {
                name: digest(folder / name) for name in ["corpus.json", "vectors.json", "lexical.sqlite"]
            },
        }
        (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), "utf-8")
        return cls(folder)

    def retrieve(self, query, method, vector=None):
        if method not in TEXT_METHODS:
            raise ValueError("未知文本基线")
        terms = list(dict.fromkeys(tokens(query)))[:64]
        lexical = []
        if terms and method != "bge":
            expression = " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)
            with sqlite3.connect(
                f"file:{(self.folder / 'lexical.sqlite').as_posix()}?mode=ro", uri=True
            ) as db:
                lexical = [
                    r[0]
                    for r in db.execute(
                        "SELECT chunk_id FROM chunks WHERE chunks MATCH ? ORDER BY bm25(chunks),chunk_id LIMIT 40",
                        (expression,),
                    )
                ]
        dense = []
        if method != "bm25":
            value = np.asarray(vector, dtype=np.float32)
            if (
                value.shape != (self.manifest["dimension"],)
                or not np.isfinite(value).all()
                or np.linalg.norm(value) == 0
            ):
                raise ValueError("查询向量维度/数值不合法；必须使用同版本BGE-M3")
            dense = [r["__id__"] for r in self.vectors.query(value, top_k=40)]
        ids = lexical if method == "bm25" else dense if method == "bge" else rrf(lexical, dense)
        return [{**self.by_id[ident], "rank": rank + 1} for rank, ident in enumerate(ids)]
