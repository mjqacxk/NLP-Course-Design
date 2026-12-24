"""Persisted blind, rubric-based human grading. No model clients and no gold approvals."""

import hashlib
import json
import secrets
import sqlite3
import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel, Field

from .parsing import digest
from .quality import fingerprint
from .rag import MODES
from .text_baseline import TEXT_METHODS
from .store import now

GRADES = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0}
SUPPORT = {"supported": 1.0, "partial": 0.5, "unsupported": 0.0, "uncertain": None}
CITATION = {"correct": 1.0, "partial": 0.5, "incorrect": 0.0, "not_applicable": None}
ERRORS = {"retrieval_missing", "alias", "relation", "ocr", "generation", "other"}
ERRORS.update(
    {
        "diagram_missing",
        "chunk_break",
        "entity_missing",
        "relation_direction",
        "retrieval_noise",
        "context_truncation",
        "citation_error",
        "api_failure",
    }
)


class Claim(BaseModel):
    text: str = Field(default="", max_length=4000)
    support: Literal["supported", "partial", "unsupported", "uncertain"]
    source_indices: list[int] = Field(default_factory=list)
    citation_supported: bool | None = None


class Start(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    kind: Literal["formal", "practice"] = "formal"
    run_id: str = Field(default="", max_length=100)


class Scores(BaseModel):
    claims: list[Claim] = Field(default_factory=list, max_length=50)
    retrieval_sufficiency: Literal["sufficient", "partial", "insufficient", "uncertain"] | None = None
    refusal_correct: bool | None = None
    points: dict[str, Literal["correct", "partial", "incorrect"] | None] = Field(default_factory=dict)
    evidence_support: Literal["supported", "partial", "unsupported", "uncertain"] | None = None
    citation_grade: Literal["correct", "partial", "incorrect", "not_applicable"] | None = None
    error_tags: list[str] = Field(default_factory=list, max_length=6)
    notes: str = Field(default="", max_length=8000)


class Save(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)
    revision: int = Field(ge=0)
    answer_sha256: str
    action: Literal["draft", "submit"] = "draft"
    scores: Scores


class Owner(BaseModel):
    reviewer: str = Field(min_length=1, max_length=100)


class Adjudication(Owner):
    other_session_id: str
    question_id: str
    mode: str
    repeat: int = Field(ge=0)
    point_id: str
    labels_sha256: str
    final_grade: Literal["correct", "partial", "incorrect"]
    reason: str = Field(min_length=1, max_length=8000)


class Cursor(Owner):
    question_id: str
    answer_id: str


def answer_hash(answer):
    return hashlib.sha256(answer.encode("utf-8")).hexdigest()


def scorable(row):
    return (
        row.get("status", "success") == "success"
        and isinstance(row.get("answer"), str)
        and bool(row["answer"].strip())
    )


def source_view(e):
    """Whitelist source fields: timing, mode and retrieval metadata stay private."""
    page = e.get("page_start", e.get("page", 1))
    ident = e["document_id"]
    return {
        "document_id": ident,
        "page_start": page,
        "page_end": e.get("page_end", page),
        "name": e.get("name", e.get("document_name", ident)),
        "title": e.get("title", "课件证据"),
        "text": e.get("text", e.get("quote", "")),
        "url": f"/api/documents/{ident}/file#page={page}",
        "image_url": f"/api/documents/{ident}/pages/{page}/image",
    }


def rubric_score(question, scores):
    points = question["scoring_points"]
    if any(scores["points"].get(p["id"]) not in GRADES for p in points):
        return None
    return sum(p["weight"] * GRADES[scores["points"][p["id"]]] for p in points) / sum(
        p["weight"] for p in points
    )


def resource_summary(rows):
    """Read measured usage only; unknown measurements stay null rather than zero."""
    result = {}
    for mode in sorted({r["mode"] for r in rows}):
        values = [r for r in rows if r["mode"] == mode]
        delays = [r["elapsed_s"] for r in values if isinstance(r.get("elapsed_s"), (int, float))]
        currencies = {c for r in values for c in r.get("estimated_cost_by_currency", {})}
        item = {
            "n": len(values),
            "elapsed_s": sum(delays) / len(delays) if delays else None,
            "elapsed_s_n": len(delays),
            "total_estimated_cost_by_currency": {},
        }
        for currency in currencies:
            costs = [r.get("estimated_cost_by_currency", {}).get(currency) for r in values]
            item["total_estimated_cost_by_currency"][currency] = (
                sum(costs) if costs and all(isinstance(c, (int, float)) for c in costs) else None
            )
        for field in ["api_calls", "llm_requests", "embedding_requests", "input_tokens", "output_tokens"]:
            observed = [r.get(field) for r in values]
            item["total_" + field] = (
                sum(observed) if observed and all(isinstance(v, (int, float)) for v in observed) else None
            )
        result[mode] = item
    return result


def read_formal_run(root, path):
    from research.stage6_experiments import load_frozen

    campaign = json.loads((path / "manifest.json").read_text("utf-8"))
    methods = campaign.get("methods", campaign.get("modes", []))
    if (
        campaign.get("phase") not in (6, "rectification")
        or campaign.get("run_type") != "formal"
        or not methods
        or len(set(methods)) != len(methods)
        or any(m not in (*MODES, *TEXT_METHODS) for m in methods)
    ):
        raise ValueError("仅接入方法清单有效且绑定冻结题集的正式运行")
    payload = {
        k: v
        for k, v in campaign.items()
        if k not in {"plan_hash", "llm_budget_id", "embedding_budget_id"}
    }
    if fingerprint(payload)[:20] != campaign["plan_hash"]:
        raise ValueError("实验清单哈希不匹配")
    manifest, questions = load_frozen(root, campaign["dataset_version"])
    if manifest["kind"] == "answerable":
        from research.stage5_experiments import check_formal

        check_formal(questions)
        if any(q["question_type"] == "unanswerable" for q in questions):
            raise ValueError("可答与拒答集合不能混入同一评分会话")
    elif any(q["question_type"] != "unanswerable" for q in questions):
        raise ValueError("拒答集合包含可答题")
    if (
        campaign["dataset_sha256"] != fingerprint(questions)
        or campaign["dataset_file_sha256"] != manifest["dataset_sha256"]
        or campaign["dataset_kind"] != manifest["kind"]
        or campaign["index_id"] != manifest["index_id"]
    ):
        raise ValueError("运行与冻结金标准不匹配")
    repeats = campaign.get("repeats")
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise ValueError("重复次数无效")
    rows, checks, seen = [], {}, set()
    checks[str((path / "manifest.json").relative_to(root))] = digest(path / "manifest.json")
    for file in sorted((path / "tasks").glob("*.json")):
        row = json.loads(file.read_text("utf-8"))
        key = (row["question_id"], row["mode"], row["repeat"])
        if key in seen:
            raise ValueError("运行含重复任务")
        seen.add(key)
        rows.append(row)
        checks[str(file.relative_to(root))] = digest(file)
    expected = {(q["id"], m, r) for q in questions for m in methods for r in range(repeats)}
    if seen - expected:
        raise ValueError("运行包含冻结题集之外的任务")
    for r in rows:
        if r.get("status") == "success" and (
            r.get("index_id") != campaign["index_id"]
            or r.get("question") != next(q["question"] for q in questions if q["id"] == r["question_id"])
        ):
            raise ValueError("成功答案与冻结题目或索引不匹配")
    for qid, method, repeat in sorted(expected - seen):
        q = next(q for q in questions if q["id"] == qid)
        rows.append(
            {
                "question_id": qid,
                "question": q["question"],
                "question_type": q["question_type"],
                "mode": method,
                "repeat": repeat,
                "status": "not_run",
                "answer": "",
                "citations": [],
            }
        )
    return campaign, questions, rows, checks, any(scorable(r) for r in rows), len(expected)


class AnswerReview:
    def __init__(self, settings):
        self.s = settings
        self.path = settings.data_dir / "answer_review.sqlite"
        with self.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS sessions(
                id TEXT PRIMARY KEY,reviewer TEXT,kind TEXT,source_run TEXT,snapshot TEXT,
                created_at TEXT,revealed_at TEXT,cursor TEXT);
            CREATE TABLE IF NOT EXISTS grades(
                seq INTEGER PRIMARY KEY AUTOINCREMENT,session_id TEXT,answer_id TEXT,revision INTEGER,
                payload TEXT,UNIQUE(session_id,answer_id,revision));
            CREATE TABLE IF NOT EXISTS adjudications(seq INTEGER PRIMARY KEY AUTOINCREMENT,
                first_session TEXT,second_session TEXT,payload TEXT);
            """)

    def connect(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def run_data(self, path):
        return read_formal_run(self.s.root, path)

    def run_paths(self):
        return [
            p
            for folder in ["research/stage6/runs", "research/rectification/runs"]
            for p in (self.s.root / folder).glob("*/manifest.json")
        ]

    def runs(self):
        result = []
        for file in sorted(self.run_paths()):
            row = {"id": file.parent.name, "ready": False}
            try:
                campaign, questions, rows, _, ready, total = self.run_data(file.parent)
                row.update(
                    ready=ready,
                    kind=campaign["dataset_kind"],
                    questions=len(questions),
                    method_count=len(campaign.get("methods", campaign.get("modes", []))),
                    total_answers=total,
                    successful=sum(r.get("status") == "success" for r in rows),
                    finished=bool(rows) and all(r.get("status") not in {
                        "pending", "not_run", "unknown", "cancelled", "budget_stopped"
                    } for r in rows),
                    message="可评分成功答案；全部失败/未完成任务保留在可靠性分母"
                    if ready
                    else "尚无可评分回答；计划任务与失败仍可核查",
                )
            except (ValueError, KeyError, OSError, TypeError) as exc:
                row["message"] = str(exc)
            result.append(row)
        return result

    def create(self, body):
        reviewer = body.reviewer.strip()
        if not reviewer:
            raise ValueError("请填写评分人")
        if body.kind == "practice":
            questions = [
                {
                    "id": "practice-1",
                    "question": "【离线练习】示例系统Alpha包含哪两个模块？",
                    "reference_answer": "示例系统Alpha包含甲模块和乙模块。",
                    "question_type": "fact",
                    "scoring_points": [
                        {"id": "p1", "text": "包含甲模块", "weight": 1},
                        {"id": "p2", "text": "包含乙模块", "weight": 2},
                    ],
                    "gold_evidence": [],
                }
            ]
            examples = [
                "Alpha包含甲模块和乙模块。",
                "Alpha包含甲模块。",
                "Alpha包含丙模块和丁模块。",
                "Alpha包含甲模块和乙模块，并声称速度提升100倍。",
                "示例中提到甲和乙，但没有完整说明模块关系。",
            ]
            rows = [
                {
                    "question_id": "practice-1",
                    "mode": mode,
                    "repeat": 0,
                    "answer": examples[i],
                    "citations": [],
                    "task_id": "practice-" + mode,
                }
                for i, mode in enumerate(MODES)
            ]
            snapshot = {
                "checks": {},
                "dataset_version": "practice-not-gold",
                "questions": questions,
                "raw_rows": rows,
                "groups": [],
                "source_manifest": {},
            }
        else:
            path = next(
                (p.parent for p in self.run_paths() if p.parent.name == body.run_id),
                None,
            )
            if path is None:
                raise ValueError("正式运行不存在；先人工审核金标准并完成获批实验")
            campaign, questions, rows, checks, ready, _ = self.run_data(path)
            if not ready:
                raise ValueError("尚无成功回答可供评分；失败任务仍保留")
            with self.connect() as db:
                existing = db.execute(
                    "SELECT id FROM sessions WHERE kind='formal' AND source_run=? AND reviewer=? ORDER BY created_at LIMIT 1",
                    (body.run_id, reviewer),
                ).fetchone()
            if existing:
                return self.view(existing["id"], reviewer)
            snapshot = {
                "checks": checks,
                "dataset_version": campaign["dataset_version"],
                "questions": questions,
                "raw_rows": rows,
                "groups": [],
                "source_manifest": campaign,
            }
        for q in questions:
            for repeat in sorted({r["repeat"] for r in rows if r["question_id"] == q["id"]}):
                answers = [dict(r) for r in rows if r["question_id"] == q["id"] and r["repeat"] == repeat]
                secrets.SystemRandom().shuffle(answers)
                for i, answer in enumerate(answers):
                    answer.setdefault("answer", "")
                    answer.update(
                        blind_id=uuid.uuid4().hex,
                        label=chr(65 + i),
                        answer_sha256=answer_hash(answer["answer"]),
                    )
                snapshot["groups"].append(
                    {"id": uuid.uuid4().hex, "question_id": q["id"], "repeat": repeat, "answers": answers}
                )
        ident = uuid.uuid4().hex
        with self.connect() as db:
            db.execute(
                "INSERT INTO sessions VALUES (?,?,?,?,?,?,NULL,?)",
                (
                    ident,
                    reviewer,
                    body.kind,
                    body.run_id,
                    json.dumps(snapshot, ensure_ascii=False),
                    now(),
                    "{}",
                ),
            )
        return self.view(ident, reviewer)

    def session(self, ident, reviewer, db=None):
        if db is None:
            with self.connect() as conn:
                return self.session(ident, reviewer, conn)
        row = db.execute("SELECT * FROM sessions WHERE id=?", (ident,)).fetchone()
        if row is None:
            raise HTTPException(404, "评分会话不存在")
        if row["reviewer"] != reviewer.strip():
            raise HTTPException(403, "请使用创建此会话的评分人名称")
        snapshot = json.loads(row["snapshot"])
        if row["kind"] == "formal":
            from research.stage6_experiments import load_frozen

            load_frozen(self.s.root, snapshot["dataset_version"])
            for path, checksum in snapshot["checks"].items():
                if not (self.s.root / path).is_file() or digest(self.s.root / path) != checksum:
                    raise ValueError("原始实验结果已改变，评分已停止；原有裁决仍保留")
        return dict(row), snapshot

    def states(self, db, ident):
        return {
            r["answer_id"]: json.loads(r["payload"])
            for r in db.execute(
                "SELECT answer_id,payload FROM grades WHERE session_id=? ORDER BY seq", (ident,)
            )
        }

    def view(self, ident, reviewer):
        with self.connect() as db:
            session, snapshot = self.session(ident, reviewer, db)
            states = self.states(db, ident)
        groups = []
        for group in snapshot["groups"]:
            q = next(q for q in snapshot["questions"] if q["id"] == group["question_id"])
            answers = []
            for answer in group["answers"]:
                state = states.get(answer["blind_id"], {})
                answers.append(
                    {
                        "id": answer["blind_id"],
                        "label": answer["label"],
                        "text": answer["answer"],
                        "answer_sha256": answer["answer_sha256"],
                        "citations": [source_view(s) for s in answer.get("citations", [])],
                        "revision": state.get("revision", 0),
                        "status": state.get("status", "pending"),
                        "scorable": bool(scorable(answer)),
                        "execution_status": answer.get("status", "success"),
                        "failure_reason": answer.get("message", "")
                        if session["revealed_at"]
                        else "任务未得到可评分回答"
                        if not scorable(answer)
                        else "",
                        "scores": state.get("scores", Scores().model_dump()),
                        "rubric_score": rubric_score(q, state.get("scores", Scores().model_dump())),
                        "reviewed_at": state.get("reviewed_at"),
                        **({"mode": answer["mode"]} if session["revealed_at"] else {}),
                    }
                )
            groups.append(
                {
                    "id": group["id"],
                    "question_id": q["id"],
                    "repeat": group["repeat"],
                    "question": q["question"],
                    "reference_answer": q["reference_answer"],
                    "question_type": q["question_type"],
                    "scoring_points": q["scoring_points"],
                    "gold_sources": [source_view(e) for e in q["gold_evidence"]],
                    "answers": answers,
                }
            )
        planned_total = sum(len(g["answers"]) for g in groups)
        total = sum(a["scorable"] for g in groups for a in g["answers"])
        done = sum(a["status"] == "submitted" for g in groups for a in g["answers"])
        return {
            "id": ident,
            "reviewer": session["reviewer"],
            "kind": session["kind"],
            "created_at": session["created_at"],
            "revealed_at": session["revealed_at"],
            "dataset_version": snapshot["dataset_version"],
            "groups": groups,
            "cursor": json.loads(session["cursor"]),
            "progress": {
                "submitted": done,
                "total": total,
                "planned": planned_total,
                "not_scorable": planned_total - total,
            },
            "summary": self.summary(session, snapshot, states) if session["revealed_at"] else None,
        }

    def list_sessions(self, reviewer):
        with self.connect() as db:
            rows = db.execute(
                "SELECT id,kind,created_at,revealed_at FROM sessions WHERE reviewer=? ORDER BY created_at DESC",
                (reviewer.strip(),),
            ).fetchall()
        return [dict(r) for r in rows]

    def save(self, ident, answer_id, body):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            session, snapshot = self.session(ident, body.reviewer, db)
            if session["revealed_at"]:
                raise ValueError("模式已揭示，盲审评分已锁定")
            answer = next(
                (a for g in snapshot["groups"] for a in g["answers"] if a["blind_id"] == answer_id), None
            )
            if answer is None:
                raise HTTPException(404, "匿名答案不存在")
            if not scorable(answer):
                raise ValueError("失败或未完成任务不能伪装为可评分回答")
            q = next(q for q in snapshot["questions"] if q["id"] == answer["question_id"])
            state = self.states(db, ident).get(answer_id, {})
            if state.get("revision", 0) != body.revision or body.answer_sha256 != answer["answer_sha256"]:
                raise HTTPException(409, "答案或评分版本已更新，请刷新后继续")
            scores = body.scores.model_dump()
            ids = {p["id"] for p in q["scoring_points"]}
            if set(scores["points"]) - ids or set(scores["error_tags"]) - ERRORS:
                raise ValueError("得分点或错误类型不在当前评分表中")
            if body.action == "submit":
                if any(not c["text"].strip() for c in scores["claims"]):
                    raise ValueError("请填写或移除空的主张标注")
                if (
                    rubric_score(q, scores) is None
                    or scores["evidence_support"] is None
                    or scores["citation_grade"] is None
                ):
                    raise ValueError("请逐点评分，并判断证据支持和引用准确性后提交")
                if (
                    scores["citation_grade"] == "not_applicable"
                    and session["kind"] != "practice"
                    and (q["question_type"] != "unanswerable" or answer.get("citations"))
                ):
                    raise ValueError("可答题缺少来源应评引用错误；不适用仅用于无引用的拒答题")
                if not answer.get("citations") and scores["citation_grade"] in {"correct", "partial"}:
                    raise ValueError("答案没有可核验引用，不能标为引用正确")
                if snapshot["source_manifest"].get("protocol") == "course-evaluation-v2":
                    if scores["retrieval_sufficiency"] is None:
                        raise ValueError("请单独判断检索证据是否足以回答")
                    if q["question_type"] == "unanswerable" and scores["refusal_correct"] is None:
                        raise ValueError("拒答题需单独判断拒答是否正确")
                if any(
                    i < 0 or i >= len(answer.get("citations", []))
                    for c in scores["claims"]
                    for i in c["source_indices"]
                ):
                    raise ValueError("主张对应证据编号无效")
            if body.action == "draft" and scores == state.get("scores"):
                return {"saved": True, "revision": state["revision"], "status": state["status"]}
            record = {
                "answer_id": answer_id,
                "answer_sha256": answer["answer_sha256"],
                "revision": state.get("revision", 0) + 1,
                "status": "submitted" if body.action == "submit" else "draft",
                "scores": scores,
                "reviewer": session["reviewer"],
                "reviewer_kind": "human",
                "blind_at_submission": True,
                "reviewed_at": now(),
            }
            db.execute(
                "INSERT INTO grades(session_id,answer_id,revision,payload) VALUES (?,?,?,?)",
                (ident, answer_id, record["revision"], json.dumps(record, ensure_ascii=False)),
            )
        return {
            "saved": True,
            "revision": record["revision"],
            "status": record["status"],
            "reviewed_at": record["reviewed_at"],
        }

    def reveal(self, ident, reviewer):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            session, snapshot = self.session(ident, reviewer, db)
            states = self.states(db, ident)
            if any(
                states.get(a["blind_id"], {}).get("status") != "submitted"
                for g in snapshot["groups"]
                for a in g["answers"]
                if scorable(a)
            ):
                raise ValueError("所有匿名答案提交评分后才能揭示模式")
            if not session["revealed_at"]:
                db.execute("UPDATE sessions SET revealed_at=? WHERE id=?", (now(), ident))
        return self.view(ident, reviewer)

    def labels(self, session, snapshot, states):
        rows = []
        for group in snapshot["groups"]:
            q = next(q for q in snapshot["questions"] if q["id"] == group["question_id"])
            for answer in group["answers"]:
                state = states.get(answer["blind_id"], {})
                if state.get("status") != "submitted":
                    continue
                scores = state["scores"]
                support = scores["evidence_support"]
                claims = [c for c in scores.get("claims", []) if c["support"] != "uncertain"]
                rows.append(
                    {
                        "question_id": q["id"],
                        "mode": answer["mode"],
                        "repeat": group["repeat"],
                        "answer_sha256": answer["answer_sha256"],
                        "reviewer": state["reviewer"],
                        "reviewer_kind": "human",
                        "reviewed_at": state["reviewed_at"],
                        "blind_answer_id": answer["blind_id"],
                        "blind_label": answer["label"],
                        "review_revision": state["revision"],
                        "human_accuracy": int(all(v == "correct" for v in scores["points"].values())),
                        "rubric_score": rubric_score(q, scores),
                        "faithfulness": SUPPORT[support],
                        "citation_accuracy": CITATION[scores["citation_grade"]],
                        "unsupported_answer": None if support == "uncertain" else int(support != "supported"),
                        "answer_relevance": None,
                        "unsupported_claim_rate": sum(c["support"] != "supported" for c in claims)
                        / len(claims)
                        if claims
                        else None,
                        "claims_judged": len(claims),
                        "claim_judgments": scores.get("claims", []),
                        "evidence_sufficiency": {"sufficient": 1.0, "partial": 0.5, "insufficient": 0.0}.get(
                            scores.get("retrieval_sufficiency")
                        ),
                        "refusal_correct": scores.get("refusal_correct"),
                        "point_scores": scores["points"],
                        "evidence_support": scores["evidence_support"],
                        "citation_grade": scores["citation_grade"],
                        "error_tags": scores["error_tags"],
                        "notes": scores["notes"],
                        "blind_at_submission": True,
                        "dataset_version": snapshot["dataset_version"],
                        "session_id": session["id"],
                        "evaluation_kind": session["kind"],
                        "content_type": (q.get("research") or {}).get("content_type"),
                        "evidence_types": (q.get("research") or {}).get("evidence_types", []),
                        "split": (q.get("research") or {}).get("split", "unassigned"),
                    }
                )
        return rows

    def summary(self, session, snapshot, states):
        labels = self.labels(session, snapshot, states)
        from research.paired_analysis import paired_analysis

        result = {}
        for mode in sorted({r["mode"] for r in snapshot["raw_rows"]}):
            rows = [r for r in labels if r["mode"] == mode]
            result[mode] = {"n": len(rows)}
            for field in [
                "rubric_score",
                "human_accuracy",
                "faithfulness",
                "citation_accuracy",
                "unsupported_answer",
                "unsupported_claim_rate",
                "evidence_sufficiency",
                "refusal_correct",
            ]:
                values = [r[field] for r in rows if r[field] is not None]
                result[mode][field] = sum(values) / len(values) if values else None
                result[mode][field + "_n"] = len(values)
        return {
            "kind": session["kind"],
            "dataset_kind": "refusal"
            if all(q["question_type"] == "unanswerable" for q in snapshot["questions"])
            else "answerable",
            "modes": result,
            "reliability": {
                m: {
                    "planned": sum(r["mode"] == m for r in snapshot["raw_rows"]),
                    "scorable": sum(r["mode"] == m and bool(scorable(r)) for r in snapshot["raw_rows"]),
                    "scored": sum(r["mode"] == m for r in labels),
                    "states": {
                        status: sum(
                            r["mode"] == m and r.get("status", "success") == status
                            for r in snapshot["raw_rows"]
                        )
                        for status in sorted({r.get("status", "success") for r in snapshot["raw_rows"]})
                    },
                }
                for m in sorted({r["mode"] for r in snapshot["raw_rows"]})
            },
            "observed_resources": resource_summary(snapshot["raw_rows"])
            if session["kind"] == "formal"
            else {},
            "citation_definition": "Answer-level ordinal citation score 1/0.5/0; not per-citation precision.",
            "score_definition": "Per-answer sum(weight*grade)/sum(weight); grade=1/0.5/0. Macro mean across questions/repeats. Strict accuracy requires all points correct. Null judgments excluded per metric, denominator shown.",
            "formal_results": session["kind"] == "formal",
            "paired": paired_analysis(labels),
            "by_content_type": {
                kind: paired_analysis([r for r in labels if r.get("content_type") == kind])
                for kind in sorted({r["content_type"] for r in labels if r.get("content_type")})
            },
        }


def answer_review_router(settings):
    router = APIRouter(prefix="/api/answer-review")
    service = AnswerReview(settings)

    @router.get("/runs")
    def runs():
        return service.runs()

    @router.get("/sessions")
    def sessions(reviewer: str = ""):
        return service.list_sessions(reviewer)

    @router.post("/sessions")
    def create(body: Start):
        return service.create(body)

    @router.get("/sessions/{ident}")
    def view(ident: str, reviewer: str):
        return service.view(ident, reviewer)

    @router.post("/sessions/{ident}/answers/{answer_id}")
    def save(ident: str, answer_id: str, body: Save):
        return service.save(ident, answer_id, body)

    @router.post("/sessions/{ident}/reveal")
    def reveal(ident: str, body: Owner):
        return service.reveal(ident, body.reviewer)

    @router.get("/sessions/{ident}/agreement")
    def agreement_report(ident: str, reviewer: str):
        from research.paired_analysis import agreement

        with service.connect() as db:
            session, snapshot = service.session(ident, reviewer, db)
            if not session["revealed_at"] or session["kind"] != "formal":
                raise ValueError("正式独立评分完成并揭示后才可比较评分者")
            first = service.labels(session, snapshot, service.states(db, ident))
            others = db.execute(
                "SELECT id,reviewer FROM sessions WHERE kind='formal' AND source_run=? AND reviewer!=? AND revealed_at IS NOT NULL",
                (session["source_run"], session["reviewer"]),
            ).fetchall()
            results = []
            for other in others:
                osession, osnapshot = service.session(other["id"], other["reviewer"], db)
                second = service.labels(osession, osnapshot, service.states(db, other["id"]))
                results.append(
                    {
                        "other_reviewer": other["reviewer"],
                        "other_session_id": other["id"],
                        "labels_sha256": fingerprint([first, second]),
                        **agreement(first, second),
                    }
                )
            adjudications = [
                json.loads(r[0])
                for r in db.execute(
                    "SELECT payload FROM adjudications WHERE first_session=? ORDER BY seq", (ident,)
                )
            ]
        return {
            "independent_human_raters": 1 + len(results),
            "comparisons": results,
            "status": "available" if results else "pending_second_human_review",
            "adjudications": adjudications,
        }

    @router.post("/sessions/{ident}/adjudicate")
    def adjudicate(ident: str, body: Adjudication):
        report = agreement_report(ident, body.reviewer)
        comparison = next(
            (r for r in report["comparisons"] if r["other_session_id"] == body.other_session_id), None
        )
        if comparison is None or comparison["labels_sha256"] != body.labels_sha256:
            raise ValueError("独立评分版本不匹配")
        if not any(
            all(d[k] == getattr(body, k) for k in ["question_id", "mode", "repeat", "point_id"])
            for d in comparison["disagreements"]
        ):
            raise ValueError("该项不是已记录的评分分歧")
        record = {
            **body.model_dump(),
            "reviewed_at": now(),
            "reviewer_kind": "human",
            "original_ratings_preserved": True,
        }
        with service.connect() as db:
            db.execute(
                "INSERT INTO adjudications(first_session,second_session,payload) VALUES (?,?,?)",
                (ident, body.other_session_id, json.dumps(record, ensure_ascii=False)),
            )
        return record

    @router.post("/sessions/{ident}/cursor")
    def cursor(ident: str, body: Cursor):
        with service.connect() as db:
            _, snapshot = service.session(ident, body.reviewer, db)
            if not any(
                g["question_id"] == body.question_id
                and any(a["blind_id"] == body.answer_id for a in g["answers"])
                for g in snapshot["groups"]
            ):
                raise ValueError("题目与匿名答案不匹配")
            db.execute("UPDATE sessions SET cursor=? WHERE id=?", (json.dumps(body.model_dump()), ident))
        return {"saved": True}

    @router.get("/sessions/{ident}/export/{kind}")
    def export(ident: str, kind: Literal["blind", "labels", "scored", "summary", "history"], reviewer: str):
        with service.connect() as db:
            session, snapshot = service.session(ident, reviewer, db)
            states = service.states(db, ident)
            if kind in {"labels", "scored", "summary"} and not session["revealed_at"]:
                raise ValueError("完成全部评分并揭示模式后方可导出模式对应结果")
            if kind == "blind":
                rows = [service.view(ident, reviewer)]
            elif kind == "history":
                rows = [
                    json.loads(r[0])
                    for r in db.execute(
                        "SELECT payload FROM grades WHERE session_id=? ORDER BY seq", (ident,)
                    )
                ]
            else:
                labels = service.labels(session, snapshot, states)
                if kind == "summary":
                    return service.summary(session, snapshot, states)
                rows = labels
                if kind == "scored":
                    labels_by_key = {(r["question_id"], r["mode"], r["repeat"]): r for r in labels}
                    rows = [
                        {
                            **r,
                            **labels_by_key.get((r["question_id"], r["mode"], r["repeat"]), {}),
                            "human_judgment": labels_by_key.get((r["question_id"], r["mode"], r["repeat"])),
                        }
                        for r in snapshot["raw_rows"]
                    ]
        return Response(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": f'attachment; filename="{session["kind"]}-{kind}.jsonl"'},
        )

    return router
