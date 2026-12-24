"""Read-only graph projection and server-side human review; never edits extraction storage."""

import hashlib
import json
import re
import sqlite3
import unicodedata

import networkx as nx
from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .store import now

TYPES = ("fact", "concept", "comparison", "single_chapter", "cross_chapter", "multi_hop", "unanswerable")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def folded(name):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", name)).casefold()


def project_graph(items, aliases):
    """Explicit aliases only. Keep raw members, evidence and descriptions after edge coalescing."""
    names = {n["name"] for n in items if n["kind"] == "entity"}
    rules = {r["alias"]: r["canonical"] for r in aliases}
    if len(rules) != len(aliases) or any(
        a not in names or b not in names or a == b for a, b in rules.items()
    ):
        raise ValueError("别名必须唯一且指向同一快照中的不同现有实体")

    def resolve(name):
        seen = set()
        while name in rules:
            if name in seen:
                raise ValueError("别名存在循环")
            seen.add(name)
            name = rules[name]
        return name

    for name in rules:
        resolve(name)
    nodes, edges = {}, {}
    for item in items:
        if item["kind"] == "entity":
            name = resolve(item["name"])
            target = nodes.setdefault(
                name,
                {
                    "id": name,
                    "name": name,
                    "kind": "entity",
                    "raw_members": [],
                    "descriptions": [],
                    "types": [],
                    "sources": [],
                },
            )
            target["types"] = sorted(set(target["types"] + [item["type"]]))
        else:
            pair = tuple(sorted((resolve(item["source"]), resolve(item["target"]))))
            target = edges.setdefault(
                pair,
                {
                    "id": fingerprint(pair)[:20],
                    "kind": "relation",
                    "source": pair[0],
                    "target": pair[1],
                    "raw_members": [],
                    "descriptions": [],
                    "sources": [],
                },
            )
        target["raw_members"].append(item["id"])
        target["descriptions"].extend(item["description"].split("<SEP>"))
        target["sources"] = list(
            {
                (s["document_id"], s["page_start"], s["page_end"], s.get("chunk_id")): s
                for s in target["sources"] + item["sources"]
            }.values()
        )
    for item in [*nodes.values(), *edges.values()]:
        item["descriptions"] = list(dict.fromkeys(item["descriptions"]))
    return {
        "nodes": list(nodes.values()),
        "edges": list(edges.values()),
        "rules": aliases,
        "changes": {
            "entities_before": len(names),
            "entities_after": len(nodes),
            "relations_before": sum(i["kind"] == "relation" for i in items),
            "relations_after": len(edges),
            "self_loops_after": sum(a == b for a, b in edges),
        },
    }


def graph_snapshot(settings, store):
    path = (
        settings.data_dir
        / "indexes"
        / settings.index_id
        / settings.index_id
        / "graph_chunk_entity_relation.graphml"
    )
    if not path.exists():
        return {"snapshot": "empty", "items": [], "directed": False, "index_id": settings.index_id}
    graph = nx.read_graphml(path)
    sources = {
        r["chunk_id"]: r
        for r in store.rows(
            """SELECT c.*,d.name FROM chunk_sources c
        JOIN documents d ON c.document_id=d.id WHERE c.index_id=?""",
            (settings.index_id,),
        )
    }
    items = []

    def add(kind, ident, data, **extra):
        chunk_ids = [v for v in data.get("source_id", "").split("<SEP>") if v]
        refs = [
            {
                **sources[k],
                "url": f"/api/documents/{sources[k]['document_id']}/file#page={sources[k]['page_start']}",
            }
            for k in chunk_ids
            if k in sources
        ]
        items.append(
            {
                "kind": kind,
                "id": ident,
                "description": data.get("description", ""),
                "type": data.get("entity_type", data.get("keywords", "unspecified")),
                "chunk_ids": chunk_ids,
                "missing_chunk_ids": [k for k in chunk_ids if k not in sources],
                "sources": refs,
                "properties": data,
                **extra,
            }
        )

    for name, data in graph.nodes(data=True):
        add("entity", name, data, name=name)
    for src, dst, data in graph.edges(data=True):
        add(
            "relation",
            fingerprint(sorted([src, dst]))[:20],
            data,
            source=src,
            target=dst,
            name=src + " ↔ " + dst,
        )
    groups = {}
    for name in graph.nodes:
        groups.setdefault(folded(name), []).append(name)
    return {
        "snapshot": hashlib.sha256(path.read_bytes()).hexdigest(),
        "index_id": settings.index_id,
        "directed": graph.is_directed(),
        "items": items,
        "alias_candidates": [v for v in groups.values() if len(v) > 1],
        "isolated": list(nx.isolates(graph)),
        "path": str(path),
    }


def validate_qa(row, store, scope=None):
    issues = []
    if row.get("question_type") not in TYPES:
        issues.append("unknown_question_type")
    if not row.get("reference_answer", "").strip():
        issues.append("missing_reference_answer")
    gold = row.get("gold_evidence", [])
    if row.get("question_type") != "unanswerable" and not gold:
        issues.append("missing_gold_evidence")
    if row.get("question_type") == "unanswerable" and not row.get("scope_absence_confirmed"):
        issues.append("absence_not_confirmed")
    for e in gold:
        actual = store.rows(
            "SELECT text FROM pages WHERE document_id=? AND page=?", (e.get("document_id"), e.get("page"))
        )
        if not actual:
            issues.append("invalid_source_page")
        elif not e.get("quote", "").strip() or e["quote"] not in actual[0]["text"]:
            issues.append("quote_not_in_ocr")
        if scope is not None and (e.get("document_id"), e.get("page")) not in scope:
            issues.append("gold_outside_index_scope")
    return sorted(set(issues))


class ReviewDB:
    def __init__(self, path):
        self.path = path
        with self.connect() as db:
            db.executescript("""CREATE TABLE IF NOT EXISTS reviews(
                seq INTEGER PRIMARY KEY AUTOINCREMENT, snapshot TEXT, kind TEXT, item_id TEXT, payload TEXT, created_at TEXT);
                CREATE TABLE IF NOT EXISTS aliases(
                seq INTEGER PRIMARY KEY AUTOINCREMENT, snapshot TEXT, payload TEXT, created_at TEXT);
                CREATE TABLE IF NOT EXISTS qa(
                seq INTEGER PRIMARY KEY AUTOINCREMENT, item_id TEXT, payload TEXT, created_at TEXT);""")

    def connect(self):
        return sqlite3.connect(self.path, timeout=30)

    def reviews(self, snapshot):
        with self.connect() as db:
            rows = db.execute(
                "SELECT payload FROM reviews WHERE snapshot=? ORDER BY seq", (snapshot,)
            ).fetchall()
        return {r["item_id"]: r for (raw,) in rows for r in [json.loads(raw)]}

    def alias_state(self, snapshot):
        with self.connect() as db:
            row = db.execute(
                "SELECT payload FROM aliases WHERE snapshot=? ORDER BY seq DESC LIMIT 1", (snapshot,)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def qa_state(self):
        with self.connect() as db:
            rows = db.execute("SELECT payload FROM qa ORDER BY seq").fetchall()
        return {r["id"]: r for (raw,) in rows for r in [json.loads(raw)]}

    def append(self, table, row, snapshot=None):
        payload = json.dumps(row, ensure_ascii=False)
        with self.connect() as db:
            if table == "qa":
                db.execute(
                    "INSERT INTO qa(item_id,payload,created_at) VALUES (?,?,?)", (row["id"], payload, now())
                )
            elif table == "reviews":
                db.execute(
                    "INSERT INTO reviews(snapshot,kind,item_id,payload,created_at) VALUES (?,?,?,?,?)",
                    (snapshot, row["kind"], row["item_id"], payload, now()),
                )
            elif table == "aliases":
                db.execute(
                    "INSERT INTO aliases(snapshot,payload,created_at) VALUES (?,?,?)",
                    (snapshot, payload, now()),
                )
            else:
                raise ValueError("未知审核表")


def quality_metrics(items, reviews, aliases):
    result = {}
    for kind in ("entity", "relation"):
        chosen = [reviews[i["id"]] for i in items if i["kind"] == kind and i["id"] in reviews]
        decided = [r for r in chosen if r["label"] in ("correct", "error")]
        result[kind + "_accuracy"] = (
            sum(r["label"] == "correct" for r in decided) / len(decided) if decided else None
        )
        result[kind + "_denominator"] = len(decided)
        result[kind + "_uncertain"] = sum(r["label"] == "uncertain" for r in chosen)
    evidence = [
        reviews[i["id"]]
        for i in items
        if i["kind"] == "relation"
        and i["id"] in reviews
        and reviews[i["id"]].get("evidence_supported") is not None
    ]
    result["no_evidence_relation_ratio"] = (
        sum(not r["evidence_supported"] for r in evidence) / len(evidence) if evidence else None
    )
    result["evidence_denominator"] = len(evidence)
    adjudicated = [r for r in aliases if r.get("reviewer") and r.get("conflict") is not None]
    result["alias_conflict_rate"] = (
        sum(r["conflict"] for r in adjudicated) / len(adjudicated) if adjudicated else None
    )
    result["alias_denominator"] = len(adjudicated)
    return result


class GraphReview(BaseModel):
    snapshot: str
    item_id: str
    label: str
    reviewer: str = Field(min_length=1, max_length=100)
    notes: str = Field(default="", max_length=8000)
    evidence_supported: bool | None = None
    direction_correct: bool | None = None


class AliasEdit(BaseModel):
    snapshot: str
    alias: str
    canonical: str
    reviewer: str = Field(min_length=1, max_length=100)
    reason: str = Field(min_length=1, max_length=2000)
    conflict: bool = False
    remove: bool = False


class QAReview(BaseModel):
    id: str
    question: str = Field(min_length=2, max_length=4000)
    reference_answer: str = Field(default="", max_length=16000)
    question_type: str
    gold_evidence: list[dict] = Field(default_factory=list, max_length=30)
    review_status: str
    reviewer: str = Field(min_length=1, max_length=100)
    review_notes: str = Field(default="", max_length=8000)
    scope_absence_confirmed: bool = False
    base_revision: int = 0


def quality_router(settings, store):
    router = APIRouter(prefix="/api/quality")
    db = ReviewDB(settings.data_dir / "review.sqlite")
    target = settings.root / "research/stage4"

    def read(name, default):
        path = target / name
        return json.loads(path.read_text("utf-8")) if path.exists() else default

    def snapshot():
        snap = graph_snapshot(settings, store)
        state = db.alias_state(snap["snapshot"])
        defaults = read("aliases.json", {})
        rules = (
            state["rules"]
            if state
            else defaults.get("rules", [])
            if defaults.get("snapshot") == snap["snapshot"]
            else []
        )
        snap["aliases"] = rules
        snap["reviews"] = db.reviews(snap["snapshot"])
        snap["projection"] = project_graph(snap["items"], rules)
        snap["metrics"] = quality_metrics(snap["items"], snap["reviews"], rules)
        # Deterministic round-robin strata by document / kind / type; all items remain available.
        strata = {}
        for item in snap["items"]:
            docs = sorted({s["document_id"] for s in item["sources"]})
            strata.setdefault((tuple(docs), item["kind"], item["type"]), []).append(item["id"])
        sample = []
        for rank in range(max((len(v) for v in strata.values()), default=0)):
            for key in sorted(strata):
                if rank < len(strata[key]):
                    sample.append(strata[key][rank])
        snap["sample_order"] = sample
        return snap

    def candidates():
        path = settings.root / "research/datasets/candidates.jsonl"
        base = (
            [json.loads(line) for line in path.read_text("utf-8-sig").splitlines() if line.strip()]
            if path.exists()
            else []
        )
        changes = db.qa_state()
        drafts = {r["id"]: r for r in read("priority_questions.json", [])}
        scope = {(p["document_id"], p["page"]) for p in read("expansion_plan.json", {}).get("pages", [])}
        for row in base:
            row.update(changes.get(row["id"], {}))
            row["draft"] = drafts.get(row["id"])
            row["issues"] = validate_qa(row, store, scope)
        return base

    @router.get("/graph")
    def get_graph():
        return snapshot()

    @router.post("/graph/review")
    def save_graph(body: GraphReview):
        if not body.reviewer.strip():
            raise ValueError("审核人不能为空")
        snap = snapshot()
        if body.snapshot != snap["snapshot"]:
            raise HTTPException(409, "图谱快照已改变，请刷新后审核")
        item = next((i for i in snap["items"] if i["id"] == body.item_id), None)
        if item is None or body.label not in ("correct", "error", "uncertain"):
            raise ValueError("审核对象或标签无效")
        row = {**body.model_dump(), "kind": item["kind"], "reviewed_at": now(), "reviewer_kind": "human"}
        db.append("reviews", row, body.snapshot)
        return {"saved": True, "review": row}

    @router.post("/aliases")
    def save_alias(body: AliasEdit):
        if not body.reviewer.strip():
            raise ValueError("审核人不能为空")
        snap = snapshot()
        if snap["snapshot"] != body.snapshot:
            raise HTTPException(409, "图谱快照已改变")
        names = {n["name"] for n in snap["items"] if n["kind"] == "entity"}
        if body.alias not in names or body.canonical not in names:
            raise ValueError("实体不存在")
        rules = [r for r in snap["aliases"] if r["alias"] != body.alias]
        if not body.remove:
            rules.append(
                {**body.model_dump(exclude={"snapshot", "remove"}), "reviewed_at": now(), "origin": "human"}
            )
        projection = project_graph(snap["items"], rules)
        db.append("aliases", {"rules": rules, "edit": body.model_dump(), "reviewed_at": now()}, body.snapshot)
        return {"saved": True, "changes": projection["changes"]}

    @router.get("/questions")
    def questions():
        rows = candidates()
        return {
            "items": rows,
            "approved": sum(r["review_status"] == "approved" for r in rows),
            "priority_ids": [r["id"] for r in read("priority_questions.json", [])],
        }

    @router.post("/questions/review")
    def save_question(body: QAReview):
        if not body.reviewer.strip():
            raise ValueError("审核人不能为空")
        current = next((r for r in candidates() if r["id"] == body.id), None)
        if current is None:
            raise ValueError("问题不存在")
        if body.base_revision != current.get("revision", 0):
            raise HTTPException(409, "问题已被其他审核修改，请刷新")
        row = body.model_dump(exclude={"base_revision"})
        if row["review_status"] not in ("pending", "approved", "rejected"):
            raise ValueError("审核状态无效")
        if row["question_type"] not in TYPES:
            raise ValueError("问题类型无效")
        # Approval confirms corpus evidence; experimental scope is checked again by the runner.
        issues = validate_qa(row, store)
        if row["review_status"] == "approved" and issues:
            raise ValueError("不能批准：" + ", ".join(issues))
        row.update(reviewed_at=now(), reviewer_kind="human", revision=current.get("revision", 0) + 1)
        proposed_scope = {
            (p["document_id"], p["page"]) for p in read("expansion_plan.json", {}).get("pages", [])
        }
        row["review_scope"] = fingerprint(sorted(proposed_scope))
        for evidence in row["gold_evidence"]:
            if store.rows("SELECT id FROM documents WHERE id=?", (evidence.get("document_id"),)):
                evidence["source_sha256"] = store.document(evidence["document_id"])["sha256"]
        db.append("qa", row)
        return {"saved": True, "item": row}

    @router.get("/export/{kind}")
    def export(kind: str):
        if kind == "questions":
            rows = [{k: v for k, v in r.items() if k not in ("draft", "issues")} for r in candidates()]
        elif kind == "approved":
            rows = [
                {k: v for k, v in r.items() if k not in ("draft", "issues")}
                for r in candidates()
                if r["review_status"] == "approved"
            ]
        elif kind == "graph":
            snap = snapshot()
            rows = [
                {"snapshot": snap["snapshot"], **i, "review": snap["reviews"].get(i["id"])}
                for i in snap["items"]
            ]
        elif kind == "aliases":
            rows = snapshot()["aliases"]
        elif kind == "history":
            rows = []
            with db.connect() as conn:
                for table in ("reviews", "aliases", "qa"):
                    for seq, payload, created in conn.execute(
                        f"SELECT seq,payload,created_at FROM {table} ORDER BY seq"
                    ):
                        rows.append(
                            {
                                "table": table,
                                "sequence": seq,
                                "created_at": created,
                                "payload": json.loads(payload),
                            }
                        )
        else:
            raise HTTPException(404, "未知导出类型")
        return Response(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": f'attachment; filename="{kind}-review.jsonl"'},
        )

    @router.get("/audit")
    def audit():
        return {
            "ocr": read("ocr_audit.json", {}),
            "qa": read("candidate_audit.json", {}),
            "plan": read("expansion_plan.json", {}),
            "baseline": read("audit.json", {}),
            "comparison": read("diagnostic_comparison.json", {}),
            "acceptance": read("acceptance.json", {}),
        }

    @router.get("/ocr")
    def ocr_pages(document_id: str = ""):
        path = target / "ocr_risks.jsonl"
        rows = [json.loads(line) for line in path.read_text("utf-8").splitlines()] if path.exists() else []
        return [r for r in rows if not document_id or r["document_id"] == document_id]

    @router.get("/diagnostics")
    def diagnostics():
        path = settings.root / "research/deepseek/runs/6e273870910702a5/retrieval.json"
        return json.loads(path.read_text("utf-8")) if path.exists() else {"results": []}

    return router
