"""Fast human review, append-only decisions and immutable, content-addressed gold datasets."""

import json
import sqlite3
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, StrictInt

from .parsing import digest
from .quality import fingerprint, validate_qa
from .store import now
from .research_schema import ResearchLabels, PROTOCOL, validate_labels

CATEGORIES = {
    "definition": "fact",
    "principle": "concept",
    "comparison": "comparison",
    "cross_chapter": "cross_chapter",
    "multi_hop": "multi_hop",
    "unanswerable": "unanswerable",
}
FIELDS = (
    "question",
    "reference_answer",
    "category",
    "difficulty",
    "scoring_points",
    "gold_evidence",
    "review_notes",
    "scope_absence_confirmed",
    "research",
)


class Point(BaseModel):
    id: str = Field(min_length=1, max_length=30)
    text: str = Field(default="", max_length=2000)
    weight: int = Field(default=1, ge=1, le=10, strict=True)
    evidence_indices: list[StrictInt] = Field(default_factory=list, max_length=30)


class Content(BaseModel):
    research: ResearchLabels | None = None
    question: str = Field(max_length=4000)
    reference_answer: str = Field(default="", max_length=16000)
    category: Literal["definition", "principle", "comparison", "cross_chapter", "multi_hop", "unanswerable"]
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    scoring_points: list[Point] = Field(default_factory=list, max_length=20)
    gold_evidence: list[dict] = Field(default_factory=list, max_length=30)
    review_notes: str = Field(default="", max_length=8000)
    scope_absence_confirmed: bool = False


class Edit(BaseModel):
    revision: int = Field(ge=0)
    material_version: str
    content: Content


class Decision(Edit):
    decision: Literal["approve", "reject", "pending", "verify"]
    reviewer: str = Field(min_length=1, max_length=100)
    evidence_confirmed: bool = False


class Freeze(BaseModel):
    kind: Literal["answerable", "refusal"] = "answerable"
    reviewer: str = Field(min_length=1, max_length=100)
    text_only: bool = False


def content_of(row):
    return review_content(Content(**{key: row[key] for key in FIELDS if key in row}))


def review_content(model):
    content = model.model_dump()
    labels = content["research"]
    if labels is not None:
        for key in ("point_evidence_id_groups", "image_support", "index_support"):
            if labels.get(key) is None:
                labels.pop(key, None)
    return content


def indexed_text_identity(store, index_id):
    rows = store.rows(
        "SELECT chunk_id,document_id,page_start,page_end,text FROM chunk_sources "
        "WHERE index_id=? ORDER BY chunk_id",
        (index_id,),
    )
    folder = store.data_dir / "indexes" / index_id / index_id
    files = ["kv_store_text_chunks.json", "vdb_chunks.json"]
    return {
        "sources_sha256": fingerprint(rows),
        **{name: digest(folder / name) if (folder / name).is_file() else None for name in files},
    }


class ReviewService:
    def __init__(self, settings, store):
        self.s, self.store = settings, store
        self.directory = settings.root / "research/stage6"
        self.path = settings.data_dir / "stage6_review.sqlite"
        with self.connect() as db:
            db.executescript("""CREATE TABLE IF NOT EXISTS events(
                seq INTEGER PRIMARY KEY AUTOINCREMENT, question_id TEXT, revision INTEGER, kind TEXT,
                payload TEXT, at TEXT, UNIQUE(question_id,revision));
                CREATE TABLE IF NOT EXISTS cursors(reviewer TEXT PRIMARY KEY,payload TEXT,at TEXT);
                CREATE TABLE IF NOT EXISTS freezes(version TEXT PRIMARY KEY,kind TEXT,reviewer TEXT,at TEXT);""")

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def materials(self):
        path = self.directory / "materials.json"
        if not path.exists():
            return {"items": [], "recommended_ids": [], "scope_pages": [], "material_hash": "empty"}
        material = json.loads(path.read_text("utf-8"))
        overlay = self.s.root / "research/rectification/question_audit.json"
        if overlay.exists():
            amendments = json.loads(overlay.read_text("utf-8"))["current40"]
            for row in material["items"]:
                if row["id"] in amendments:
                    row.update(amendments[row["id"]]["amendment"])
                    row["research_audit"] = amendments[row["id"]]
        suggestions = self.s.root / "research/rectification/review_suggestions_v2.json"
        if not suggestions.is_file():
            suggestions = suggestions.with_name("review_suggestions_v1.json")
        if suggestions.is_file():
            proposal = json.loads(suggestions.read_text("utf-8"))
            if (
                overlay.is_file()
                and proposal["source_material_sha256"] == digest(path)
                and proposal["prior_overlay_sha256"] == digest(overlay)
            ):
                for row in material["items"]:
                    if row["id"] in proposal["items"]:
                        row["suggestion"] = proposal["items"][row["id"]]
        return material

    def state(self, base, db=None):
        if db is None:
            with self.connect() as conn:
                return self.state(base, conn)
        events = [
            json.loads(row[0])
            for row in db.execute(
                "SELECT payload FROM events WHERE question_id=? ORDER BY revision", (base["id"],)
            )
        ]
        material_version = fingerprint(content_of(base))
        content = content_of(events[-1]["content"]) if events else content_of(base)
        decision = next((r for r in reversed(events) if r["kind"] == "decision"), None)
        status = "pending"
        if (
            decision
            and decision["revision"] == events[-1]["revision"]
            and decision["material_version"] == material_version
            and fingerprint(decision["content"]) == fingerprint(content)
        ):
            status = {
                "approve": "approved",
                "reject": "rejected",
                "pending": "pending",
                "verify": "verification_needed",
            }[decision["decision"]]
        return {
            **base,
            **content,
            "question_type": CATEGORIES[content["category"]],
            "revision": events[-1]["revision"] if events else 0,
            "material_version": material_version,
            "review_status": status,
            "reviewer": decision["reviewer"] if decision else "",
            "reviewed_at": decision["at"] if decision else "",
            "reviewer_kind": "human" if status in ("approved", "rejected") else None,
            "has_unapproved_changes": bool(
                decision and fingerprint(decision["content"]) != fingerprint(content)
            ),
            "max_score": sum(p["weight"] for p in content["scoring_points"]),
            "last_saved_at": events[-1]["at"] if events else None,
            "approval_kind": (
                "human_modified_approved"
                if fingerprint(content) != fingerprint(content_of(base))
                else "human_approved"
            )
            if status == "approved"
            else None,
        }

    def listing(self):
        materials = self.materials()
        with self.connect() as db:
            rows = [self.state(row, db) for row in materials["items"]]
        answerable = [r for r in rows if r["category"] != "unanswerable"]
        approved = [r for r in answerable if r["review_status"] == "approved"]
        return {
            **materials,
            "items": rows,
            "progress": {
                "total": len(rows),
                "answerable": len(answerable),
                "approved_answerable": len(approved),
                "approved_refusal": sum(
                    r["category"] == "unanswerable" and r["review_status"] == "approved" for r in rows
                ),
                "recommended_total": sum(r["recommended"] for r in rows),
                "recommended_approved": sum(r["recommended"] for r in approved),
                "rejected": sum(r["review_status"] == "rejected" for r in rows),
                "category_coverage": {
                    c: sum(r["category"] == c for r in approved) for c in CATEGORIES if c != "unanswerable"
                },
                "ready_to_freeze": len(approved) >= 15
                and len({(r.get("research") or {}).get("content_type", r["category"]) for r in approved})
                >= 3,
            },
        }

    def validate_approval(self, content, *, require_current=False):
        scope = {(p["document_id"], p["page"]) for p in self.materials()["scope_pages"]}
        row = {**content, "question_type": CATEGORIES[content["category"]]}
        issues = validate_qa(row, self.store, scope)
        points = content["scoring_points"]
        if len(content["question"].strip()) < 2:
            issues.append("missing_question")
        if not points or any(not p["text"].strip() for p in points):
            issues.append("missing_scoring_points")
        if len({p["id"] for p in points}) != len(points):
            issues.append("duplicate_point_ids")
        for point in points:
            if content["category"] != "unanswerable" and not point["evidence_indices"]:
                issues.append("point_missing_evidence")
            if len(set(point["evidence_indices"])) != len(point["evidence_indices"]) or any(
                isinstance(i, bool) or i < 0 or i >= len(content["gold_evidence"])
                for i in point["evidence_indices"]
            ):
                issues.append("point_evidence_index_invalid")
        if issues:
            raise ValueError("不能批准：" + ", ".join(sorted(set(issues))))
        validate_labels(
            content.get("research"), content["gold_evidence"], points, require_current=require_current
        )
        for evidence in content["gold_evidence"]:
            doc = self.store.document(evidence["document_id"])
            if digest(Path(doc["path"])) != doc["sha256"]:
                issues.append("source_pdf_changed")
            chunks = self.store.rows(
                """SELECT text FROM chunk_sources WHERE index_id=? AND document_id=?
                AND page_start<=? AND page_end>=?""",
                (self.materials()["index_id"], evidence["document_id"], evidence["page"], evidence["page"]),
            )
            if not any(evidence.get("quote", "") in c["text"] and evidence.get("quote") for c in chunks):
                issues.append("evidence_not_in_indexed_chunk")
            evidence["source_sha256"] = doc["sha256"]
        if issues:
            raise ValueError("不能批准：" + ", ".join(sorted(set(issues))))

    def save(self, ident, body, decision=False):
        base = next((r for r in self.materials()["items"] if r["id"] == ident), None)
        if base is None:
            raise HTTPException(404, "题目不存在")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = self.state(base, db)
            if body.revision != current["revision"] or body.material_version != current["material_version"]:
                raise HTTPException(409, "此题已更新，请刷新后继续；你的未提交文字可先复制保存")
            content = review_content(body.content)
            # Refusal candidates cannot silently enter the answerable accuracy denominator.
            if (base["category"] == "unanswerable") != (content["category"] == "unanswerable"):
                raise ValueError("可答与拒答集合隔离；不能在本轮审核中切换集合")
            if decision and not body.reviewer.strip():
                raise ValueError("请填写审核人")
            if decision and body.decision == "approve":
                if not body.evidence_confirmed:
                    raise ValueError("批准需明确确认答案、得分点和来源证据")
                self.validate_approval(content, require_current=base.get("research") is not None)
            if not decision and fingerprint(content) == fingerprint(content_of(current)):
                return current
            if (
                decision
                and current["review_status"]
                == {"approve": "approved", "reject": "rejected", "verify": "verification_needed"}.get(
                    body.decision
                )
                and fingerprint(content) == fingerprint(content_of(current))
                and current["reviewer"] == body.reviewer.strip()
            ):
                return current
            event = {
                "question_id": ident,
                "revision": current["revision"] + 1,
                "kind": "decision" if decision else "draft",
                "content": content,
                "material_version": current["material_version"],
                "at": now(),
            }
            if decision:
                event.update(
                    decision=body.decision,
                    reviewer=body.reviewer.strip(),
                    reviewer_kind="human",
                    evidence_confirmed=body.evidence_confirmed,
                )
            db.execute(
                "INSERT INTO events(question_id,revision,kind,payload,at) VALUES (?,?,?,?,?)",
                (ident, event["revision"], event["kind"], json.dumps(event, ensure_ascii=False), event["at"]),
            )
        return self.state(base)

    def freeze(self, body):
        if not body.reviewer.strip():
            raise ValueError("请填写冻结人")
        material = self.materials()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = [self.state(base, db) for base in material["items"]]
            rows = [
                r
                for r in rows
                if r["review_status"] == "approved"
                and (r["category"] == "unanswerable") == (body.kind == "refusal")
            ]
            if body.text_only:
                if body.kind != "answerable":
                    raise ValueError("文本主评测只接纳可答题")
                from research.controlled_experiments import text_admission

                excluded = set(text_admission(rows))
                rows = [r for r in rows if r["id"] not in excluded]
            if body.kind == "answerable" and (
                len(rows) < 15
                or len({(r.get("research") or {}).get("content_type", r["category"]) for r in rows}) < 3
            ):
                raise ValueError("需至少15道明确批准的可答题，覆盖至少3类；拒答题不计入")
            if not rows:
                raise ValueError("尚无已批准的拒答题")
            if len({r["question"].strip() for r in rows}) != len(rows):
                raise ValueError("获批题干存在重复，请修改或拒绝重复题后再冻结")
            records = []
            scope_hash = fingerprint(sorted((p["document_id"], p["page"]) for p in material["scope_pages"]))
            for row in sorted(rows, key=lambda r: r["id"]):
                content = content_of(row)
                self.validate_approval(content)
                records.append(
                    {
                        "id": row["id"],
                        **content,
                        "question_type": CATEGORIES[row["category"]],
                        "review_status": "approved",
                        "reviewer": row["reviewer"],
                        "reviewer_kind": "human",
                        "reviewed_at": row["reviewed_at"],
                        "review_revision": row["revision"],
                        "review_scope": scope_hash,
                        "max_score": row["max_score"],
                    }
                )
            scope = material["scope_pages"]
            for doc_id in {p["document_id"] for p in scope}:
                ready = self.store.rows(
                    "SELECT status FROM index_documents WHERE index_id=? AND document_id=?",
                    (material["index_id"], doc_id),
                )
                if not ready or ready[0]["status"] != "ready":
                    raise ValueError("索引范围尚未完成，不能冻结用于正式实验")
            graph_path = (
                self.s.data_dir
                / "indexes"
                / material["index_id"]
                / material["index_id"]
                / "graph_chunk_entity_relation.graphml"
            )
            if not graph_path.is_file():
                raise ValueError("真实图谱文件不存在，不能冻结")
            payload = {
                "schema": "human-gold-v1",
                "evaluation_protocol": PROTOCOL,
                "kind": body.kind,
                "index_id": material["index_id"],
                "graph_sha256": digest(graph_path),
                "scope_pages": scope,
                "scope_sha256": scope_hash,
                "indexed_text": indexed_text_identity(self.store, material["index_id"]),
                "records": records,
            }
            version = fingerprint(payload)
            folder = self.directory / "frozen" / (body.kind + "-" + version[:16])
            dataset = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)
            import hashlib

            manifest = {
                **{k: v for k, v in payload.items() if k != "records"},
                "version_hash": version,
                "dataset_sha256": hashlib.sha256(dataset.encode("utf-8")).hexdigest(),
                "count": len(records),
                "created_at": now(),
                "frozen_by": body.reviewer.strip(),
                "data_file": body.kind + ".jsonl",
                "category_counts": {
                    c: sum(r["category"] == c for r in records)
                    for c in CATEGORIES
                    if any(r["category"] == c for r in records)
                },
            }
            if (folder / "manifest.json").exists():
                from research.stage6_experiments import load_frozen

                existing, _ = load_frozen(self.s.root, version)
                return existing
            folder.mkdir(parents=True, exist_ok=True)
            (folder / manifest["data_file"]).write_bytes(dataset.encode("utf-8"))
            (folder / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), "utf-8")
            db.execute(
                "INSERT OR IGNORE INTO freezes VALUES (?,?,?,?)",
                (version, body.kind, body.reviewer.strip(), manifest["created_at"]),
            )
        return manifest

    def versions(self):
        return [
            json.loads(p.read_text("utf-8"))
            for p in sorted((self.directory / "frozen").glob("*/manifest.json"))
        ]


class Cursor(BaseModel):
    reviewer: str = Field(max_length=100)
    selected_id: str = Field(max_length=80)
    queue: str = Field(default="recommended", max_length=50)


def review6_router(settings, store):
    router = APIRouter(prefix="/api/stage6")
    service = ReviewService(settings, store)

    @router.get("/questions")
    def questions():
        return service.listing()

    @router.get("/scope")
    def scope():
        pages = []
        material = service.materials()
        index_id = material.get("index_id")
        chunks = store.rows(
            "SELECT chunk_id,document_id,page_start,page_end,text FROM chunk_sources "
            "WHERE index_id=? ORDER BY chunk_id",
            (index_id,),
        )
        for p in material["scope_pages"]:
            doc = store.document(p["document_id"])
            page = next(row for row in store.pages(doc["id"]) if row["page"] == p["page"])
            pages.append(
                {
                    **p,
                    "document_name": doc["name"],
                    "quote": page["text"],
                    "source_sha256": doc["sha256"],
                    "printed_slide": json.loads(page["metadata"]).get("printed_slide_number"),
                    "image_url": f"/api/documents/{doc['id']}/pages/{p['page']}/image",
                    "url": f"/api/documents/{doc['id']}/file#page={p['page']}",
                    "index_id": index_id,
                    "indexed_chunks": [
                        c
                        for c in chunks
                        if c["document_id"] == doc["id"] and c["page_start"] <= p["page"] <= c["page_end"]
                    ],
                }
            )
        return pages

    @router.post("/questions/{ident}/draft")
    def draft(ident: str, body: Edit):
        return service.save(ident, body)

    @router.post("/questions/{ident}/decision")
    def decision(ident: str, body: Decision):
        return service.save(ident, body, True)

    @router.get("/questions/{ident}/history")
    def history(ident: str):
        with service.connect() as db:
            return [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT payload FROM events WHERE question_id=? ORDER BY revision", (ident,)
                )
            ]

    @router.get("/cursor")
    def cursor(reviewer: str = ""):
        with service.connect() as db:
            row = db.execute("SELECT payload FROM cursors WHERE reviewer=?", (reviewer,)).fetchone()
        return json.loads(row[0]) if row else {}

    @router.post("/cursor")
    def save_cursor(body: Cursor):
        with service.connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO cursors VALUES (?,?,?)",
                (body.reviewer, json.dumps(body.model_dump(), ensure_ascii=False), now()),
            )
        return {"saved": True}

    @router.post("/freeze")
    def freeze(body: Freeze):
        return service.freeze(body)

    @router.get("/versions")
    def versions():
        return service.versions()

    @router.get("/export/{kind}")
    def export(kind: str):
        rows = service.listing()["items"]
        if kind == "answerable":
            rows = [r for r in rows if r["category"] != "unanswerable"]
        elif kind == "refusal":
            rows = [r for r in rows if r["category"] == "unanswerable"]
        elif kind != "all":
            raise HTTPException(404, "未知集合")
        return Response(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": f'attachment; filename="stage6-review-{kind}.jsonl"'},
        )

    @router.get("/frozen/{version}/{filename}")
    def frozen(version: str, filename: str):
        manifest = next((m for m in service.versions() if m["version_hash"] == version), None)
        if manifest is None or filename not in ("manifest.json", manifest["data_file"]):
            raise HTTPException(404, "冻结版本不存在")
        return FileResponse(
            service.directory / "frozen" / (manifest["kind"] + "-" + version[:16]) / filename,
            filename=filename,
        )

    @router.get("/plan/{version}")
    def plan(version: str):
        from research.stage6_experiments import load_frozen

        if load_frozen(settings.root, version)[0].get("evaluation_protocol") == PROTOCOL:
            from research.controlled_experiments import plan as controlled_plan

            _, campaign, _ = controlled_plan(settings, store, version, read_only=True)
            return {"campaign": campaign, "protocol": PROTOCOL}
        from research.stage6_experiments import prepare

        return prepare(settings, store, version)[1]

    return router
