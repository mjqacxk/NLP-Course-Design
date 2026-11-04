"""Stage-five review layer. Source extraction and all model clients remain untouched."""

import collections
import json
import random
import re
from difflib import SequenceMatcher

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response, FileResponse
from pydantic import BaseModel, Field

from .expansion import expansion_settings
from .quality import ReviewDB, fingerprint, folded, graph_snapshot, validate_qa
from .store import now

LABELS = ("correct", "error", "partial", "uncertain")


def graph_audit(settings, store):
    snap = graph_snapshot(expansion_settings(settings), store)
    groups = collections.defaultdict(list)
    for item in snap["items"]:
        if item["kind"] == "entity":
            groups[folded(item["name"])].append(item["name"])
    duplicates = [v for v in groups.values() if len(v) > 1]
    names = [i["name"] for i in snap["items"] if i["kind"] == "entity"]
    near = []
    for a, name in enumerate(names):
        for other in names[a + 1 :]:
            if (
                min(len(name), len(other)) >= 4
                and folded(name) != folded(other)
                and SequenceMatcher(None, folded(name), folded(other)).ratio() >= 0.86
            ):
                near.append([name, other])
    terms = json.loads((settings.root / "config/terms.json").read_text("utf-8"))["rules"]
    synonym_groups = []
    for rule in terms:
        variants = {folded(v) for v in [rule["canonical"], *rule["aliases"]]}
        present = [n for n in names if folded(n) in variants]
        if len(present) > 1:
            synonym_groups.append({"canonical": rule["canonical"], "members": present})
    allowed = {(p["document_id"], p["page"]) for p in expansion_settings(settings).kg_scope["pages"]}
    valid_types = {
        "concept",
        "artifact",
        "method",
        "organization",
        "person",
        "event",
        "data",
        "content",
        "location",
    }
    metadata = {"12x", "Mask (opt.)", "Devlin", "Chang", "Lee", "Toutanova", "ACL 2019", "华中农业大学"}
    for item in snap["items"]:
        risks = []
        if item["missing_chunk_ids"] or not item["sources"]:
            risks.append("missing_source_mapping")
        if item["kind"] == "entity":
            if any(item["name"] in pair for pair in duplicates):
                risks.append("space_case_duplicate_candidate")
            if any(item["name"] in pair for pair in near):
                risks.append("near_name_or_overmerge_candidate")
            if any(item["name"] in pair["members"] for pair in synonym_groups):
                risks.append("synonym_or_acronym_candidate")
            if item["name"] in metadata or item["type"] in {"person", "event", "organization"}:
                risks.append("metadata_or_task_scope_candidate")
            if item["type"] not in valid_types:
                risks.append("unusual_entity_type")
            if item["name"] in snap["isolated"]:
                risks.append("isolated_entity")
            if re.fullmatch(r"[\d\W_]+", item["name"]) or re.search(r"\d+[x×]|opt\.|[�]", item["name"], re.I):
                risks.append("diagram_label_or_ocr_noise_candidate")
            body = " ".join(re.sub(r"^\[SOURCE[^\]]*\]\n?", "", r["text"]) for r in item["sources"])
            if folded(item["name"]) not in folded(body):
                risks.append("name_not_literal_in_ocr_not_proof_of_error")
        else:
            if item["source"] not in names or item["target"] not in names or item["source"] == item["target"]:
                risks.append("invalid_relation")
            if len(item["description"].strip()) < 12:
                risks.append("short_relation_description")
            if re.search(r"导致|产生|预测|属于|优于|替代|保证|只能", item["description"]):
                risks.append("semantic_direction_or_inference_check")
        if not item["description"].strip():
            risks.append("empty_description")
        for source in item["sources"]:
            for page in range(source["page_start"], source["page_end"] + 1):
                rows = store.rows(
                    "SELECT text,metadata FROM pages WHERE document_id=? AND page=?",
                    (source["document_id"], page),
                )
                if not rows or (source["document_id"], page) not in allowed:
                    risks.append("invalid_or_outside_source_page")
                elif json.loads(rows[0]["metadata"]).get("formula_markers", 0):
                    risks.append("formula_source_needs_original_image")
            source["image_url"] = f"/api/documents/{source['document_id']}/pages/{source['page_start']}/image"
        item["risks"] = sorted(set(risks))
        item["review_status"] = "pending"
    alias_items = []
    for pair in duplicates:
        members = [i for i in snap["items"] if i["kind"] == "entity" and i["name"] in pair]
        alias_items.append(
            {
                "id": "alias-" + fingerprint(pair)[:20],
                "kind": "alias",
                "name": " ↔ ".join(pair),
                "description": "空格/大小写候选归并，须人工确认是同一概念；不修改原图或向量。",
                "type": "alias_candidate",
                "sources": list(
                    {(s["document_id"], s["page_start"]): s for i in members for s in i["sources"]}.values()
                ),
                "risks": ["merge_semantics_requires_human"],
                "review_status": "pending",
            }
        )
    rng = random.Random(20261031)
    samples = []
    for kind in ("entity", "relation"):
        strata = collections.defaultdict(list)
        for item in snap["items"]:
            if item["kind"] == kind:
                doc = min((s["document_id"] for s in item["sources"]), default="unmapped")
                strata[doc].append(item)
        quotas = {doc: 0 for doc in strata}
        for _ in range(min(50, sum(map(len, strata.values())))):
            doc = min((d for d in strata if quotas[d] < len(strata[d])), key=lambda d: (quotas[d], d))
            quotas[doc] += 1
        random_ids = set()
        for doc in sorted(strata):
            for item in rng.sample(sorted(strata[doc], key=lambda i: i["id"]), quotas[doc]):
                samples.append(
                    {
                        "item_id": item["id"],
                        "kind": kind,
                        "sampling": "stratified_random",
                        "stratum": doc,
                        "stratum_N": len(strata[doc]),
                        "stratum_n": quotas[doc],
                        "inclusion_probability": quotas[doc] / len(strata[doc]),
                    }
                )
                random_ids.add(item["id"])
        risky = sorted(
            (i for i in snap["items"] if i["kind"] == kind and i["id"] not in random_ids and i["risks"]),
            key=lambda i: (-len(i["risks"]), i["id"]),
        )[:20]
        samples.extend(
            {
                "item_id": i["id"],
                "kind": kind,
                "sampling": "purposive_risk",
                "stratum": "targeted",
                "inclusion_probability": None,
            }
            for i in risky
        )
    return {
        **snap,
        "alias_items": alias_items,
        "samples": samples,
        "seed": 20261031,
        "exact_duplicate_candidates": duplicates,
        "near_name_candidates": near,
        "synonym_candidates": synonym_groups,
        "risk_counts": dict(collections.Counter(r for i in snap["items"] for r in i["risks"])),
        "entity_types": dict(collections.Counter(i["type"] for i in snap["items"] if i["kind"] == "entity")),
        "note": "All flags are review candidates, not semantic error labels. Undirected storage cannot establish semantic direction.",
    }


def dataset_materials(settings, store):
    root = settings.root
    original = [
        json.loads(line)
        for line in (root / "research/datasets/candidates.jsonl").read_text("utf-8-sig").splitlines()
        if line.strip()
    ]
    priorities = json.loads((root / "research/stage4/priority_questions.json").read_text("utf-8"))
    lookup = {r["id"]: r for r in original}
    scope = {(p["document_id"], p["page"]) for p in expansion_settings(settings).kg_scope["pages"]}
    current = []
    for draft in priorities:
        row = {
            **lookup[draft["id"]],
            "question": draft["question"],
            "reference_answer": draft["reference_answer_draft"],
            "gold_evidence": draft["gold_evidence_draft"],
            "question_type": draft["question_type"],
            "review_status": "pending",
            "reviewer": "",
            "reviewed_at": "",
            "set_id": "current40",
            "draft_origin": "agent; never human gold",
            "review_notes": draft["review_notes"],
            "difficulty": lookup[draft["id"]].get("difficulty", "medium"),
            "automatic_checks": validate_qa(
                {
                    "question_type": draft["question_type"],
                    "reference_answer": draft["reference_answer_draft"],
                    "gold_evidence": draft["gold_evidence_draft"],
                },
                store,
                scope,
            ),
        }
        row["codex_notes"] = (
            "代理核对：来源页及OCR摘录可机器验证；答案正确性、歧义、多解与推理条件需人工。图/公式题必须看原图。"
        )
        row["requires_image"] = any(
            json.loads(
                store.rows(
                    "SELECT metadata FROM pages WHERE document_id=? AND page=?", (e["document_id"], e["page"])
                )[0]["metadata"]
            ).get("formula_markers", 0)
            for e in row["gold_evidence"]
        )
        for e in row["gold_evidence"]:
            e["image_url"] = f"/api/documents/{e['document_id']}/pages/{e['page']}/image"
        current.append(row)
    future = []
    for row in original:
        evidence = row.get("candidate_evidence", [])
        issues = []
        for e in evidence:
            p = store.rows(
                "SELECT text FROM pages WHERE document_id=? AND page=?", (e.get("document_id"), e.get("page"))
            )
            if not p:
                issues.append("invalid_page")
            elif not e.get("quote") or e["quote"] not in p[0]["text"]:
                issues.append("inexact_quote")
        future.append(
            {
                **row,
                "set_id": "full891",
                "automatic_checks": sorted(
                    set(issues + (["missing_reference_answer"] if not row.get("reference_answer") else []))
                ),
                "candidate_scope": "any_current40_candidate"
                if any((e["document_id"], e["page"]) in scope for e in evidence)
                else "outside_current40_candidates",
                "semantic_consistency": "human_pending",
                "ambiguity": "human_pending",
                "multiple_answers": "human_pending",
                "missing_reasoning_conditions": "human_pending",
            }
        )
    outside = []
    for number, (term, question) in enumerate(
        [
            ("CKY", "请根据这40页给出CKY算法完整动态规划递推式。"),
            ("Earley", "请根据这40页说明Earley算法的三类状态转移及复杂度。"),
            ("BLEU", "请根据这40页给出BLEU-4的完整计算公式和数值算例。"),
            ("LoRA", "请根据这40页给出LoRA的低秩矩阵训练算法及秩选择依据。"),
            ("DPO", "请根据这40页推导DPO的完整损失函数。"),
            ("ROUGE", "请根据这40页计算指定摘要的ROUGE-L分数（题目未提供摘要）。"),
        ],
        1,
    ):
        matches = [
            {"document_id": d, "page": p}
            for d, p in scope
            if term.casefold()
            in store.rows("SELECT text FROM pages WHERE document_id=? AND page=?", (d, p))[0][
                "text"
            ].casefold()
        ]
        outside.append(
            {
                "id": f"oos-{number:03}",
                "question": question,
                "reference_answer": "课程资料中证据不足，不能补造未给定的公式、数据或计算结果。",
                "question_type": "unanswerable",
                "difficulty": "medium",
                "set_id": "refusal",
                "gold_evidence": [],
                "review_status": "pending",
                "reviewer": "",
                "reviewed_at": "",
                "scope_absence_confirmed": False,
                "automatic_checks": ["human_scope_absence_confirmation_required"],
                "literal_term_matches": matches,
                "codex_notes": "术语字面命中检查仅供筛选，不能代替全范围人工拒答裁决。",
                "draft_origin": "agent outside-scope candidate",
            }
        )
    return {"current40": current, "full891": future, "refusal": outside}


def review_metrics(items, reviews, samples):
    result = {}
    for sampling in ("stratified_random", "purposive_risk"):
        scores = {}
        for kind in ("entity", "relation"):
            ids = {s["item_id"] for s in samples if s["kind"] == kind and s["sampling"] == sampling}
            labeled = [reviews[k] for k in ids if k in reviews]
            decided = [r for r in labeled if r["label"] != "uncertain"]
            scores[kind + "_precision"] = (
                sum(r["label"] == "correct" for r in decided) / len(decided) if decided else None
            )
            scores[kind + "_denominator"] = len(decided)
            scores[kind + "_partial"] = sum(r["label"] == "partial" for r in labeled)
            scores[kind + "_uncertain"] = sum(r["label"] == "uncertain" for r in labeled)
            ocr = [
                r["criteria"]["ocr_induced_error"]
                for r in labeled
                if r.get("criteria", {}).get("ocr_induced_error") is not None
            ]
            scores[kind + "_ocr_induced_error_rate"] = sum(ocr) / len(ocr) if ocr else None
            scores[kind + "_ocr_induced_error_denominator"] = len(ocr)
            if kind == "entity":
                noise = [r for r in labeled if r.get("ocr_noise") is not None]
                scores["ocr_noise_entity_ratio"] = (
                    sum(r["ocr_noise"] for r in noise) / len(noise) if noise else None
                )
                scores["ocr_noise_denominator"] = len(noise)
            else:
                supported = [r for r in labeled if r.get("evidence_supported") is not None]
                scores["no_evidence_relation_ratio"] = (
                    sum(not r["evidence_supported"] for r in supported) / len(supported)
                    if supported
                    else None
                )
                scores["evidence_denominator"] = len(supported)
        result[sampling] = scores
    aliases = [r for r in reviews.values() if r.get("kind") == "alias" and r["label"] != "uncertain"]
    result["alias_merge_precision"] = (
        sum(r["label"] == "correct" for r in aliases) / len(aliases) if aliases else None
    )
    result["alias_denominator"] = len(aliases)
    result["definition"] = (
        "strict precision: correct/(correct+partial+error); uncertain excluded. Sampling frames reported separately; no population claim."
    )
    return result


class HumanReview(BaseModel):
    criteria: dict[str, bool | None] = Field(default_factory=dict)
    snapshot: str
    item_id: str
    label: str
    reviewer: str = Field(min_length=1, max_length=100)
    notes: str = Field(default="", max_length=10000)
    evidence_supported: bool | None = None
    ocr_noise: bool | None = None
    error_category: str = ""


class QuestionReview(BaseModel):
    id: str
    set_id: str
    question: str = Field(min_length=2, max_length=4000)
    reference_answer: str = Field(default="", max_length=16000)
    question_type: str
    difficulty: str
    gold_evidence: list[dict] = Field(default_factory=list, max_length=30)
    review_status: str
    reviewer: str = Field(min_length=1, max_length=100)
    review_notes: str = ""
    scope_absence_confirmed: bool = False
    base_revision: int = 0


def stage5_router(settings, store):
    router = APIRouter(prefix="/api/stage5")
    db = ReviewDB(settings.data_dir / "stage5_review.sqlite")
    target = settings.root / "research/stage5"

    def artifact(name, default):
        path = target / name
        return json.loads(path.read_text("utf-8")) if path.exists() else default

    def questions():
        materials = artifact("datasets.json", {})
        changes = db.qa_state()
        legacy_path = settings.data_dir / "review.sqlite"
        legacy = ReviewDB(legacy_path).qa_state() if legacy_path.exists() else {}
        scope_hash = (
            fingerprint(
                sorted((p["document_id"], p["page"]) for p in expansion_settings(settings).kg_scope["pages"])
            )
            if legacy
            else None
        )
        for set_id, rows in materials.items():
            for row in rows:
                previous = legacy.get(row["id"]) if set_id == "current40" else None
                if previous and previous.get("review_scope") == scope_hash:
                    row.update(previous)
                    row["legacy_review_import"] = "read-only inheritance; new edits stay in stage5 database"
                change = changes.get(set_id + ":" + row["id"])
                if change:
                    row.update({k: v for k, v in change.items() if k != "id"})
        return materials

    @router.get("/graph")
    def graph():
        audit = artifact("graph_audit.json", {"items": [], "samples": [], "snapshot": "empty"})
        reviews = db.reviews(audit["snapshot"])
        return {
            **audit,
            "reviews": reviews,
            "metrics": review_metrics(audit["items"], reviews, audit["samples"]),
        }

    @router.post("/graph/review")
    def save_graph(body: HumanReview):
        audit = artifact("graph_audit.json", {})
        if body.snapshot != audit.get("snapshot"):
            raise HTTPException(409, "图谱快照已改变")
        item = next(
            (i for i in audit["items"] + audit.get("alias_items", []) if i["id"] == body.item_id), None
        )
        if body.label not in LABELS or not body.reviewer.strip() or item is None:
            raise ValueError("审核对象、标签或审核人无效")
        allowed = {
            "name_correct",
            "type_correct",
            "course_scope",
            "duplicate",
            "normalization_valid",
            "endpoints_correct",
            "description_correct",
            "over_inference",
            "direction_error",
            "missing_conditions",
            "noise",
            "ocr_induced_error",
        }
        if set(body.criteria) - allowed:
            raise ValueError("未知审核维度")
        row = {**body.model_dump(), "kind": item["kind"], "reviewer_kind": "human", "reviewed_at": now()}
        db.append("reviews", row, body.snapshot)
        return {"saved": True, "review": row}

    @router.get("/questions")
    def get_questions():
        data = questions()
        return {
            "sets": data,
            "approved_counts": {
                k: sum(r["review_status"] == "approved" for r in rows) for k, rows in data.items()
            },
        }

    @router.post("/questions/review")
    def save_question(body: QuestionReview):
        data = questions()
        current = next((r for r in data.get(body.set_id, []) if r["id"] == body.id), None)
        if current is None or not body.reviewer.strip():
            raise ValueError("问题或审核人无效")
        if body.base_revision != current.get("revision", 0):
            raise HTTPException(409, "审核记录已更新，请刷新")
        row = body.model_dump(exclude={"base_revision"})
        if row["review_status"] not in ("pending", "approved", "rejected") or row["difficulty"] not in (
            "easy",
            "medium",
            "hard",
        ):
            raise ValueError("状态或难度无效")
        scope = {(p["document_id"], p["page"]) for p in expansion_settings(settings).kg_scope["pages"]}
        issues = validate_qa(row, store, scope if body.set_id in ("current40", "refusal") else None)
        if body.set_id == "refusal" and row["question_type"] != "unanswerable":
            issues.append("refusal_set_requires_unanswerable")
        if row["review_status"] == "approved" and issues:
            raise ValueError("不能批准：" + ",".join(issues))
        row.update(
            id=body.set_id + ":" + body.id,
            question_id=body.id,
            reviewed_at=now(),
            reviewer_kind="human",
            revision=current.get("revision", 0) + 1,
            review_scope=fingerprint(sorted(scope)),
        )
        for evidence in row["gold_evidence"]:
            evidence["source_sha256"] = store.document(evidence["document_id"])["sha256"]
        db.append("qa", row)
        return {"saved": True, "item": row}

    @router.get("/export/{kind}")
    def export(kind: str):
        if kind in ("current40", "full891", "refusal", "approved", "approved_answerable", "approved_refusal"):
            sets = questions()
            rows = (
                sets.get(kind, [])
                if kind not in ("approved", "approved_answerable", "approved_refusal")
                else [
                    r
                    for key in ("current40", "refusal")
                    for r in sets.get(key, [])
                    if r["review_status"] == "approved"
                ]
            )
            if kind == "approved_answerable":
                rows = [r for r in rows if r["question_type"] != "unanswerable"]
            if kind == "approved_refusal":
                rows = [r for r in rows if r["question_type"] == "unanswerable"]
        elif kind == "graph":
            g = graph()
            rows = [
                {**i, "snapshot": g["snapshot"], "review": g["reviews"].get(i["id"])}
                for i in g["items"] + g.get("alias_items", [])
            ]
        else:
            raise HTTPException(404, "未知导出类型")
        return Response(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
            media_type="application/x-ndjson",
            headers={"Content-Disposition": f'attachment; filename="stage5-{kind}.jsonl"'},
        )

    @router.get("/experiments")
    def experiments():
        return artifact("experiment_dashboard.json", {"runs": [], "formal_scores": None})

    @router.get("/figures/{name}")
    def figure(name: str):
        if name not in ("efficiency.png", "efficiency.svg", "observations.csv", "manifest.json"):
            raise HTTPException(404, "图表不存在")
        path = target / "figures" / name
        if not path.exists():
            raise HTTPException(404, "图表尚未生成")
        return FileResponse(path)

    @router.get("/errors")
    def errors():
        audit = artifact("graph_audit.json", {})
        labels = db.reviews(audit.get("snapshot", "empty"))
        graph_errors = [r for r in labels.values() if r.get("label") in ("error", "partial")]
        rejected = [r for rows in questions().values() for r in rows if r["review_status"] == "rejected"]
        runs = artifact("experiment_dashboard.json", {"runs": []})["runs"]
        failures = [
            {"run": run["id"], **r} for run in runs for r in run["rows"] if r.get("status") != "success"
        ]
        return {
            "graph": graph_errors,
            "questions": rejected,
            "experiments": failures,
            "note": "Only saved judgments and actual execution failures; no invented error cases.",
        }

    return router
