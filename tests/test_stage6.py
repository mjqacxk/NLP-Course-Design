"""Only temporary fixtures receive simulated human decisions; no model network calls."""

import copy
import hashlib
import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.models import ModelUnavailable
from backend.review6 import Content, Decision, Edit, Freeze, ReviewService, content_of
from research.stage5_experiments import execute
from research.stage6_experiments import load_frozen, prepare, Stage6Service
from tests.test_stage4 import fixture


def setup(tmp_path):
    s, store, doc, text = fixture(tmp_path)
    s.llm_input_price, s.llm_output_price = 0.3, 1.2
    categories = ["definition", "principle", "comparison", "cross_chapter", "multi_hop"]
    rows = []
    for i in range(16):
        refusal = i == 15
        rows.append(
            {
                "id": f"fixture-{i}",
                "question": f"[FIXTURE] Question {i}?",
                "reference_answer": "[FIXTURE] Alpha beta gamma.",
                "category": "unanswerable" if refusal else categories[i % 5],
                "difficulty": "medium",
                "review_notes": "",
                "scope_absence_confirmed": False,
                "scoring_points": [
                    {
                        "id": "p1",
                        "text": "[FIXTURE] Alpha",
                        "weight": 1,
                        "evidence_indices": [] if refusal else [0],
                    }
                ],
                "gold_evidence": []
                if refusal
                else [{"document_id": doc["id"], "page": 1, "quote": text.strip()}],
                "recommended": not refusal,
                "recommendation_rank": i + 1,
                "review_checks": [],
                "recommendation_reason": "[FIXTURE]",
                "requires_image": False,
            }
        )
    directory = s.root / "research/stage6"
    directory.mkdir()
    (directory / "materials.json").write_text(
        json.dumps(
            {
                "items": rows,
                "scope_pages": s.kg_scope["pages"],
                "index_id": s.index_id,
                "recommended_ids": [r["id"] for r in rows[:-1]],
            }
        ),
        "utf-8",
    )
    store.execute(
        "INSERT INTO index_documents(index_id,document_id,status,completed,total) VALUES (?,?,?,?,?)",
        (s.index_id, doc["id"], "ready", 1, 1),
    )
    return s, store, doc, ReviewService(s, store)


def body(row, *, decision=None, **changes):
    content = content_of(row)
    content.update(changes)
    args = dict(
        revision=row["revision"], material_version=row["material_version"], content=Content(**content)
    )
    if decision:
        return Decision(**args, decision=decision, reviewer="unit-fixture-human", evidence_confirmed=True)
    return Edit(**args)


def approve_all(service):
    for row in service.listing()["items"][:-1]:
        service.save(row["id"], body(row, decision="approve"), True)


def frozen_fixture(tmp_path):
    s, store, doc, service = setup(tmp_path)
    approve_all(service)
    frozen = service.freeze(Freeze(reviewer="unit-fixture-human"))
    return s, store, doc, service, frozen


def test_drafts_and_rejects_never_become_gold_and_resume(tmp_path):
    s, store, _, service = setup(tmp_path)
    row = service.listing()["items"][0]
    row = service.save(row["id"], body(row, reference_answer="[FIXTURE] edited"))
    assert row["review_status"] == "pending" and row["revision"] == 1
    row = service.save(row["id"], body(row, decision="reject"), True)
    resumed = ReviewService(s, store).listing()
    assert resumed["items"][0]["review_status"] == "rejected"
    assert resumed["progress"]["approved_answerable"] == 0
    assert not (s.root / "research/stage6/frozen").exists()


def test_approval_requires_explicit_confirmation_and_named_reviewer(tmp_path):
    _, _, _, service = setup(tmp_path)
    row = service.listing()["items"][0]
    request = body(row, decision="approve")
    request.evidence_confirmed = False
    with pytest.raises(ValueError, match="明确确认"):
        service.save(row["id"], request, True)
    request.evidence_confirmed, request.reviewer = True, "  "
    with pytest.raises(ValueError, match="审核人"):
        service.save(row["id"], request, True)
    assert service.listing()["items"][0]["revision"] == 0


def test_editing_approved_content_needs_new_approval_even_if_reverted(tmp_path):
    _, _, _, service = setup(tmp_path)
    row = service.listing()["items"][0]
    approved = service.save(row["id"], body(row, decision="approve"), True)
    assert approved["reviewer_kind"] == "human" and approved["reviewed_at"]
    edited = service.save(row["id"], body(approved, reference_answer="[FIXTURE] changed"))
    assert edited["review_status"] == "pending" and edited["has_unapproved_changes"]
    reverted = service.save(row["id"], body(edited, reference_answer=approved["reference_answer"]))
    assert reverted["review_status"] == "pending"
    assert service.save(row["id"], body(reverted, decision="approve"), True)["review_status"] == "approved"


def test_concurrent_revision_and_changed_material_block_stale_submission(tmp_path):
    _, _, _, service = setup(tmp_path)
    row = service.listing()["items"][0]
    service.save(row["id"], body(row, review_notes="[FIXTURE] change"))
    with pytest.raises(HTTPException) as exc:
        service.save(row["id"], body(row, decision="approve"), True)
    assert exc.value.status_code == 409
    row = service.listing()["items"][0]
    material = service.materials()
    material["items"][0]["question"] += " updated"
    (service.directory / "materials.json").write_text(json.dumps(material), "utf-8")
    with pytest.raises(HTTPException):
        service.save(row["id"], body(row, decision="approve"), True)


@pytest.mark.parametrize(
    "change",
    [
        {"reference_answer": ""},
        {"scoring_points": []},
        {"scoring_points": [{"id": "p", "text": "", "weight": 1, "evidence_indices": [0]}]},
        {"scoring_points": [{"id": "p", "text": "Alpha", "weight": 1, "evidence_indices": [9]}]},
        {"gold_evidence": []},
        {"gold_evidence": [{"document_id": "nonexistent", "page": 1, "quote": "invented"}]},
    ],
)
def test_invalid_answers_points_and_sources_cannot_be_approved(tmp_path, change):
    _, _, _, service = setup(tmp_path)
    row = service.listing()["items"][0]
    with pytest.raises(ValueError):
        service.save(row["id"], body(row, decision="approve", **change), True)
    assert service.listing()["items"][0]["review_status"] == "pending"


def test_source_pdf_revision_and_missing_indexed_quote_block_approval(tmp_path):
    s, store, doc, service = setup(tmp_path)
    row = service.listing()["items"][0]
    store.execute("DELETE FROM chunk_sources WHERE index_id=?", (s.index_id,))
    with pytest.raises(ValueError, match="indexed_chunk"):
        service.save(row["id"], body(row, decision="approve"), True)
    from pathlib import Path

    Path(doc["path"]).write_bytes(b"changed fixture PDF")
    with pytest.raises(ValueError, match="source_pdf_changed"):
        service.save(row["id"], body(row, decision="approve"), True)


def test_refusal_requires_scope_confirmation_and_is_a_separate_frozen_set(tmp_path):
    s, _, _, service = setup(tmp_path)
    row = service.listing()["items"][-1]
    with pytest.raises(ValueError, match="absence_not_confirmed"):
        service.save(row["id"], body(row, decision="approve"), True)
    with pytest.raises(ValueError, match="隔离"):
        service.save(row["id"], body(row, category="principle"))
    service.save(row["id"], body(row, decision="approve", scope_absence_confirmed=True), True)
    assert service.listing()["progress"]["approved_answerable"] == 0
    frozen = service.freeze(Freeze(kind="refusal", reviewer="unit-fixture-human"))
    assert frozen["count"] == 1 and frozen["kind"] == "refusal"
    assert load_frozen(s.root, frozen["version_hash"])[1][0]["question_type"] == "unanswerable"
    with pytest.raises(ValueError, match="至少15"):
        service.freeze(Freeze(reviewer="unit-fixture-human"))


def test_freeze_requires_fifteen_approved_and_three_categories(tmp_path):
    _, _, _, service = setup(tmp_path)
    for row in service.listing()["items"][:14]:
        service.save(row["id"], body(row, decision="approve", category="definition"), True)
    with pytest.raises(ValueError, match="至少15"):
        service.freeze(Freeze(reviewer="unit-fixture-human"))
    row = service.listing()["items"][14]
    service.save(row["id"], body(row, decision="approve", category="definition"), True)
    with pytest.raises(ValueError, match="至少3类"):
        service.freeze(Freeze(reviewer="unit-fixture-human"))


def test_frozen_hashes_are_stable_and_tampered_bytes_rejected(tmp_path):
    s, _, _, service, frozen = frozen_fixture(tmp_path)
    manifest, records = load_frozen(s.root, frozen["version_hash"])
    assert len(records) == 15 and all(r["scoring_points"] and r["reviewed_at"] for r in records)
    assert all(r["gold_evidence"][0]["source_sha256"] for r in records)
    again = service.freeze(Freeze(reviewer="unit-fixture-human"))
    assert again == frozen
    path = next((service.directory / "frozen").glob("*/answerable.jsonl"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["dataset_sha256"]
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="已改变"):
        load_frozen(s.root, frozen["version_hash"])
    with pytest.raises(ValueError, match="已改变"):
        service.freeze(Freeze(reviewer="unit-fixture-human"))


def test_api_cursor_resume_history_and_exports(tmp_path):
    s, _, _, service = setup(tmp_path)
    with TestClient(create_app(s)) as client:
        row = client.get("/api/stage6/questions").json()["items"][0]
        response = client.post(
            "/api/stage6/questions/fixture-0/draft",
            json=body(row, review_notes="saved fixture", category="comparison").model_dump(),
        )
        assert response.status_code == 200 and response.json()["review_status"] == "pending"
        assert response.json()["question_type"] == "comparison"
        assert (
            client.post(
                "/api/stage6/cursor",
                json={"reviewer": "fixture", "selected_id": "fixture-0", "queue": "recommended"},
            ).status_code
            == 200
        )
        assert client.get("/api/stage6/cursor?reviewer=fixture").json()["selected_id"] == "fixture-0"
        assert len(client.get("/api/stage6/questions/fixture-0/history").json()) == 1
        assert len(client.get("/api/stage6/scope").json()) == 1
        assert len(client.get("/api/stage6/export/answerable").text.splitlines()) == 15
        assert len(client.get("/api/stage6/export/refusal").text.splitlines()) == 1
        assert client.get("/api/stage6/versions").json() == []
        assert client.post("/api/stage6/freeze", json={"reviewer": "fixture"}).status_code == 400
    assert service.listing()["progress"]["approved_answerable"] == 0


def test_five_mode_plan_is_offline_frozen_and_independently_budgeted(tmp_path, monkeypatch):
    s, store, _, _, frozen = frozen_fixture(tmp_path)
    import research.stage6_experiments as module

    monkeypatch.setattr(module, "expansion_settings", lambda _: copy.copy(s))
    cfg, report, records = prepare(s, store, frozen["version_hash"])
    c = report["campaign"]
    assert report["queries"] == 75 and report["expected_llm_requests"] == 135
    assert c["modes"] == ["naive", "local", "global", "hybrid", "mix"]
    assert c["llm_budget_id"].startswith("stage6-") and c["embedding_budget_id"].startswith("stage6-")
    assert not cfg.enabled and not cfg.embed_enabled and not cfg.kg_embedding_enabled
    assert cfg.llm_authorization.name == "stage6_experiment_authorization.json"
    assert not report["model_calls_started"] and report["persistent_llm_usage"]["requests"] == 0
    assert len(records) == 15 and c["llm_caps"]["requests"] == 225
    assert c["dataset_version"] == frozen["version_hash"] and c["prompt_sha256"]
    service = Stage6Service(cfg, store, c, tmp_path / "recorded")
    with pytest.raises(ModelUnavailable):
        service.authorize("query")
    assert prepare(s, store, frozen["version_hash"])[1]["campaign"] == c


def test_persisted_stage6_reservations_survive_planning_and_caps_are_checked(tmp_path, monkeypatch):
    from backend.budget import TokenBudget

    s, store, _, _, frozen = frozen_fixture(tmp_path)
    import research.stage6_experiments as module

    monkeypatch.setattr(module, "expansion_settings", lambda _: copy.copy(s))
    cfg, report, _ = prepare(s, store, frozen["version_hash"])
    caps = report["campaign"]["llm_caps"]
    budget = TokenBudget(s.data_dir / "llm_usage.sqlite", cfg.llm_budget_id, caps)
    budget.reserve(1000, 500, 0.001)
    updated = prepare(s, store, frozen["version_hash"])[1]
    assert updated["persistent_llm_usage"] == {
        "requests": 1,
        "input_tokens": 1000,
        "output_tokens": 500,
        "cost": 0.001,
    }
    assert updated["persistent_embedding_usage"]["requests"] == 0
    with budget.connect() as db:
        db.execute(
            "UPDATE campaigns SET spec=? WHERE id=?",
            (json.dumps({**caps, "requests": 99}), cfg.llm_budget_id),
        )
    with pytest.raises(ValueError, match="预算配置"):
        prepare(s, store, frozen["version_hash"])


def test_duplicate_approved_questions_cannot_be_frozen(tmp_path):
    _, _, _, service = setup(tmp_path)
    approve_all(service)
    rows = service.listing()["items"]
    service.save(rows[1]["id"], body(rows[1], decision="approve", question=rows[0]["question"]), True)
    with pytest.raises(ValueError, match="重复"):
        service.freeze(Freeze(reviewer="unit-fixture-human"))


async def test_frozen_stage6_plan_resume_has_no_repeat_calls_and_keeps_raw(tmp_path, monkeypatch):
    s, store, _, _, frozen = frozen_fixture(tmp_path)
    import research.stage6_experiments as module

    monkeypatch.setattr(module, "expansion_settings", lambda _: copy.copy(s))
    cfg, report, records = prepare(s, store, frozen["version_hash"])
    calls = []

    class Provider:
        def usage(self, operation):
            return {"api_calls": 0, "input_tokens": 0, "output_tokens": 0}

    class FixtureService:
        provider = Provider()

        def __init__(self, *args):
            pass

        def authorize(self, action):
            pass

        async def query(self, question, mode):
            calls.append((question, mode))
            return {
                "answer": "[FIXTURE]",
                "data": {},
                "citations": [],
                "metadata": {},
                "operation_id": "fixture",
            }

        async def close(self):
            pass

    out = tmp_path / "isolated-stage6-run"
    await execute(cfg, store, records, report["campaign"], out, service_factory=FixtureService, max_jobs=2)
    assert len(calls) == 2
    result = await execute(cfg, store, records, report["campaign"], out, service_factory=FixtureService)
    assert len(calls) == len(result) == 75 and len(set(calls)) == 75
    await execute(cfg, store, records, report["campaign"], out, service_factory=FixtureService)
    assert len(calls) == 75
    assert len((out / "raw.jsonl").read_text("utf-8").splitlines()) == 75
    summary = json.loads((out / "summary.json").read_text("utf-8"))
    assert summary["refusal_modes"] == {} and len(summary["answerable_modes"]) == 5
