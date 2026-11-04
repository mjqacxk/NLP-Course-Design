"""Human OCR interventions are versioned separately from immutable source OCR and graphs."""

import json
import sqlite3
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .quality import fingerprint
from .parsing import digest
from .store import now

KINDS = ("text_typo", "missing_text", "formula_layout", "diagram_description", "chunk_boundary")


class Correction(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    revision: int = Field(ge=0)
    original_sha256: str
    kind: Literal["text_typo", "missing_text", "formula_layout", "diagram_description", "chunk_boundary"]
    revised_text: str = Field(max_length=30000)
    reason: str = Field(default="", max_length=8000)
    status: Literal["draft", "human_approved", "human_rejected"] = "draft"
    original_image_checked: bool = False


class EvidenceReview:
    def __init__(self, settings, store):
        self.s, self.store = settings, store
        self.path = settings.data_dir / "research_evidence.sqlite"
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS corrections(seq INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT,page INTEGER,revision INTEGER,payload TEXT,UNIQUE(document_id,page,revision))""")

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def pages(self, scope="current40"):
        allowed = None
        path = self.s.root / "config/kg_expansion.json"
        if scope == "current40":
            allowed = (
                {(p["document_id"], p["page"]) for p in json.loads(path.read_text("utf-8"))["pages"]}
                if path.exists()
                else set()
            )
        with self.connect() as db:
            changes = {
                (d, p): json.loads(raw)
                for d, p, raw in db.execute("SELECT document_id,page,payload FROM corrections ORDER BY seq")
            }
        result = []
        for row in self.store.rows(
            "SELECT p.*,d.name,d.sha256 FROM pages p JOIN documents d ON d.id=p.document_id WHERE d.removed=0 ORDER BY d.name,p.page"
        ):
            if allowed is not None and (row["document_id"], row["page"]) not in allowed:
                continue
            meta = json.loads(row["metadata"])
            result.append(
                {
                    "document_id": row["document_id"],
                    "page": row["page"],
                    "name": row["name"],
                    "original_text": row["text"],
                    "original_sha256": fingerprint([row["sha256"], row["page"], row["text"]]),
                    "risks": {
                        k: meta.get(k)
                        for k in [
                            "formula_markers",
                            "needs_review",
                            "ocr_confidence_mean",
                            "printed_slide_number",
                        ]
                    },
                    "image_url": f"/api/documents/{row['document_id']}/pages/{row['page']}/image",
                    "correction": changes.get((row["document_id"], row["page"])),
                }
            )
        return result

    def save(self, document, page, body):
        original = next(
            (p for p in self.pages("all") if p["document_id"] == document and p["page"] == page), None
        )
        if original is None:
            raise ValueError("源页面不存在")
        doc = self.store.document(document)
        if digest(Path(doc["path"])) != doc["sha256"]:
            raise ValueError("原PDF已变化，不能批准旧OCR修订")
        if not body.reviewer.strip() or body.original_sha256 != original["original_sha256"]:
            raise ValueError("审核人为空或原文版本已变化")
        if body.status == "human_approved" and (
            not body.original_image_checked or not body.revised_text.strip() or not body.reason.strip()
        ):
            raise ValueError("批准修订需核对原图、填写修订全文与修改依据")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT max(revision) FROM corrections WHERE document_id=? AND page=?", (document, page)
            ).fetchone()
            if (row[0] or 0) != body.revision:
                raise HTTPException(409, "修订已更新，请刷新")
            value = {
                **body.model_dump(),
                "revision": body.revision + 1,
                "reviewer": body.reviewer.strip(),
                "reviewed_at": now(),
                "original_text": original["original_text"],
                "source_page": page,
                "document_id": document,
                "reviewer_kind": "human" if body.status.startswith("human_") else None,
                "intervention": "information_addition"
                if body.kind == "diagram_description"
                else "text_correction",
            }
            db.execute(
                "INSERT INTO corrections(document_id,page,revision,payload) VALUES (?,?,?,?)",
                (document, page, value["revision"], json.dumps(value, ensure_ascii=False)),
            )
        return value


def evidence_router(settings, store):
    service = EvidenceReview(settings, store)
    router = APIRouter(prefix="/api/research-evidence")

    @router.get("/pages")
    def pages(scope: Literal["current40", "all"] = "current40"):
        return service.pages(scope)

    @router.post("/pages/{document}/{page}")
    def save(document: str, page: int, body: Correction):
        return service.save(document, page, body)

    @router.get("/variants/{kind}")
    def variant(kind: Literal["text_correction", "information_addition"]):
        rows = [
            p["correction"]
            for p in service.pages("all")
            if p["correction"]
            and p["correction"]["status"] == "human_approved"
            and p["correction"]["intervention"] == kind
        ]
        return {
            "kind": kind,
            "version": fingerprint(rows),
            "records": rows,
            "index_built": False,
            "scope": "human-approved interventions only; source OCR unchanged",
        }

    @router.get("/pages/{document}/{page}/history")
    def history(document: str, page: int):
        with service.connect() as db:
            return [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT payload FROM corrections WHERE document_id=? AND page=? ORDER BY revision",
                    (document, page),
                )
            ]

    return router
