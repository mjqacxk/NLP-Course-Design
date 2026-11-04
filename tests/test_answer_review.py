"""All grades and model answers are isolated fixtures; production labels stay untouched."""

import copy
import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.answer_review import AnswerReview, Scores, Save, Start, resource_summary
from backend.main import create_app
from backend.quality import fingerprint
from backend.rag import MODES
from research.import_judgments import merge
from tests.test_stage6 import frozen_fixture


def practice(tmp_path):
    from backend.config import ROOT, Settings

    s = Settings(root=ROOT, data_dir=tmp_path / "data")
    s.root = tmp_path
    service = AnswerReview(s)
    view = service.create(Start(kind="practice", reviewer="fixture-human"))
    return s, service, view


def test_missing_resource_measurements_are_not_reported_as_zero_cost():
    summary = resource_summary(
        [
            {"mode": "naive", "elapsed_s": 2.0, "estimated_cost_by_currency": {"USD": 0.01}},
            {"mode": "naive"},
        ]
    )["naive"]
    assert summary["elapsed_s"] == 2 and summary["elapsed_s_n"] == 1
    assert summary["total_estimated_cost_by_currency"]["USD"] is None
    assert summary["total_input_tokens"] is None


def request(answer, *, action="submit", **changes):
    scores = {
        "points": {"p1": "correct", "p2": "partial"},
        "evidence_support": "supported",
        "citation_grade": "not_applicable",
        "error_tags": [],
        "notes": "[FIXTURE]",
    }
    scores.update(changes)
    return Save(
        reviewer="fixture-human",
        revision=answer["revision"],
        answer_sha256=answer["answer_sha256"],
        action=action,
        scores=Scores(**scores),
    )


def submit_all(service, view):
    for group in view["groups"]:
        for answer in group["answers"]:
            service.save(view["id"], answer["id"], request(answer))


def formal(tmp_path, monkeypatch):
    from research.stage6_experiments import prepare
    import research.stage6_experiments as module

    s, store, doc, _, frozen = frozen_fixture(tmp_path)
    monkeypatch.setattr(module, "expansion_settings", lambda _: copy.copy(s))
    cfg, report, records = prepare(s, store, frozen["version_hash"])
    campaign = report["campaign"]
    path = s.root / "research/stage6/runs" / campaign["plan_hash"]
    (path / "tasks").mkdir(parents=True)
    (path / "manifest.json").write_text(json.dumps(campaign), "utf-8")
    for question in records:
        for mode in MODES:
            ident = fingerprint([question["id"], mode, 0])[:24]
            row = {
                "task_id": ident,
                "question_id": question["id"],
                "question": question["question"],
                "question_type": question["question_type"],
                "mode": mode,
                "repeat": 0,
                "status": "success",
                "index_id": cfg.index_id,
                "answer": "[FIXTURE] Alpha beta gamma.",
                "elapsed_s": 999,
                "input_tokens": 999,
                "retrieval": {"secret_mode": mode},
                "citations": [
                    {
                        "document_id": doc["id"],
                        "page_start": 1,
                        "page_end": 1,
                        "name": doc["name"],
                        "text": "Alpha beta gamma.",
                        "secret_mode": mode,
                    }
                ],
            }
            (path / "tasks" / (ident + ".json")).write_text(json.dumps(row), "utf-8")
    return s, AnswerReview(s), path


def test_practice_is_explicitly_separate_and_order_persists(tmp_path):
    s, service, view = practice(tmp_path)
    assert view["kind"] == "practice" and view["dataset_version"] == "practice-not-gold"
    assert len(view["groups"][0]["answers"]) == 5
    assert [a["label"] for a in view["groups"][0]["answers"]] == list("ABCDE")
    assert all("mode" not in a for a in view["groups"][0]["answers"])
    assert AnswerReview(s).view(view["id"], "fixture-human") == view
    assert not (s.root / "research/stage6/frozen").exists()
    assert not (s.data_dir / "llm_usage.sqlite").exists()


def test_formal_response_hides_modes_timing_costs_and_private_source_fields(tmp_path, monkeypatch):
    _, service, _ = formal(tmp_path, monkeypatch)
    run = service.runs()[0]
    assert run["ready"] and run["total_answers"] == run["successful"] == 75
    view = service.create(Start(run_id=run["id"], reviewer="fixture-human"))
    blob = json.dumps(view)
    for key in ['"mode":', '"elapsed_s":', '"input_tokens":', '"secret_mode":', '"task_id":']:
        assert key not in blob
    for mode in MODES:
        assert mode not in blob
    assert len(view["groups"]) == 15 and view["summary"] is None
    assert service.create(Start(run_id=run["id"], reviewer="fixture-human"))["id"] == view["id"]
    a = view["groups"][0]["answers"][0]
    with pytest.raises(ValueError, match="不适用"):
        service.save(view["id"], a["id"], request(a, points={"p1": "correct"}))


def test_draft_never_counts_as_submitted_and_reveal_is_blocked(tmp_path):
    _, service, view = practice(tmp_path)
    a = view["groups"][0]["answers"][0]
    service.save(view["id"], a["id"], request(a, action="draft", points={"p1": "correct"}))
    current = service.view(view["id"], "fixture-human")
    assert current["progress"]["submitted"] == 0
    assert current["groups"][0]["answers"][0]["rubric_score"] is None
    with pytest.raises(ValueError, match="所有匿名答案"):
        service.reveal(view["id"], "fixture-human")


@pytest.mark.parametrize(
    "changes",
    [
        {"points": {"p1": "correct"}},
        {"evidence_support": None},
        {"citation_grade": None},
        {"points": {"alien": "correct"}},
        {"error_tags": ["invented"]},
        {"citation_grade": "correct"},
    ],
)
def test_incomplete_or_invalid_scores_cannot_be_submitted(tmp_path, changes):
    _, service, view = practice(tmp_path)
    a = view["groups"][0]["answers"][0]
    with pytest.raises(ValueError):
        service.save(view["id"], a["id"], request(a, **changes))
    assert service.view(view["id"], "fixture-human")["progress"]["submitted"] == 0


def test_score_weights_partial_credit_null_denominators_and_lock(tmp_path):
    _, service, view = practice(tmp_path)
    submit_all(service, view)
    a = service.view(view["id"], "fixture-human")["groups"][0]["answers"][0]
    service.save(view["id"], a["id"], request(a, evidence_support="uncertain"))
    revealed = service.reveal(view["id"], "fixture-human")
    assert revealed["revealed_at"] and not revealed["summary"]["formal_results"]
    assert set(revealed["summary"]["modes"]) == set(MODES)
    for metrics in revealed["summary"]["modes"].values():
        assert metrics["rubric_score"] == pytest.approx(2 / 3)
        assert metrics["human_accuracy"] == 0
        assert metrics["citation_accuracy"] is None and metrics["citation_accuracy_n"] == 0
    assert sum(m["faithfulness_n"] for m in revealed["summary"]["modes"].values()) == 4
    assert sum(m["unsupported_answer_n"] for m in revealed["summary"]["modes"].values()) == 4
    assert all("mode" in a for a in revealed["groups"][0]["answers"])
    with pytest.raises(ValueError, match="锁定"):
        service.save(view["id"], a["id"], request(a, action="draft"))


def test_editing_submitted_score_returns_to_draft_and_requires_resubmission(tmp_path):
    _, service, view = practice(tmp_path)
    submit_all(service, view)
    a = service.view(view["id"], "fixture-human")["groups"][0]["answers"][0]
    service.save(view["id"], a["id"], request(a, action="draft", notes="[FIXTURE] changed"))
    assert service.view(view["id"], "fixture-human")["progress"]["submitted"] == 4
    with pytest.raises(ValueError):
        service.reveal(view["id"], "fixture-human")


def test_conflicts_wrong_answer_hash_and_owner_do_not_overwrite(tmp_path):
    _, service, view = practice(tmp_path)
    a = view["groups"][0]["answers"][0]
    wrong = request(a)
    wrong.answer_sha256 = "changed"
    with pytest.raises(HTTPException) as err:
        service.save(view["id"], a["id"], wrong)
    assert err.value.status_code == 409
    service.save(view["id"], a["id"], request(a))
    with pytest.raises(HTTPException) as err:
        service.save(view["id"], a["id"], request(a))
    assert err.value.status_code == 409
    with pytest.raises(HTTPException) as err:
        service.view(view["id"], "other-person")
    assert err.value.status_code == 403


def test_partial_run_keeps_missing_tasks_and_allows_available_answer_grading(tmp_path, monkeypatch):
    _, service, path = formal(tmp_path, monkeypatch)
    next((path / "tasks").glob("*.json")).unlink()
    run = service.runs()[0]
    assert run["ready"] and run["successful"] == 74
    view = service.create(Start(run_id=run["id"], reviewer="fixture-human"))
    assert view["progress"]["planned"] == 75
    assert view["progress"]["total"] == 74 and view["progress"]["not_scorable"] == 1
    missing = next(a for g in view["groups"] for a in g["answers"] if not a["scorable"])
    with pytest.raises(ValueError, match="不能伪装"):
        service.save(view["id"], missing["id"], request(missing))


def test_changed_raw_answer_blocks_existing_review_without_erasing_grades(tmp_path, monkeypatch):
    _, service, path = formal(tmp_path, monkeypatch)
    view = service.create(Start(run_id=path.name, reviewer="fixture-human"))
    a = view["groups"][0]["answers"][0]
    service.save(view["id"], a["id"], request(a, points={"p1": "correct"}, citation_grade="correct"))
    file = next((path / "tasks").glob("*.json"))
    row = json.loads(file.read_text("utf-8"))
    row["answer"] = "[FIXTURE] changed"
    file.write_text(json.dumps(row), "utf-8")
    with pytest.raises(ValueError, match="原始实验结果已改变"):
        service.view(view["id"], "fixture-human")
    with service.connect() as db:
        assert db.execute("SELECT COUNT(*) FROM grades").fetchone()[0] == 1


def test_api_exports_do_not_unblind_early_and_cursor_history_resume(tmp_path):
    s, _, _ = practice(tmp_path)
    with TestClient(create_app(s)) as client:
        view = client.post(
            "/api/answer-review/sessions", json={"kind": "practice", "reviewer": "fixture-human"}
        ).json()
        ident = view["id"]
        base = f"/api/answer-review/sessions/{ident}"
        a = view["groups"][0]["answers"][0]
        for kind in ["labels", "summary", "scored"]:
            assert client.get(base + f"/export/{kind}?reviewer=fixture-human").status_code == 400
        assert '"mode":' not in client.get(base + "/export/blind?reviewer=fixture-human").text
        assert (
            client.post(
                base + "/cursor",
                json={"reviewer": "fixture-human", "question_id": "practice-1", "answer_id": a["id"]},
            ).status_code
            == 200
        )
        assert client.post(base + "/answers/" + a["id"], json=request(a).model_dump()).status_code == 200
        resumed = client.get(base + "?reviewer=fixture-human").json()
        assert resumed["cursor"]["answer_id"] == a["id"] and resumed["progress"]["submitted"] == 1
        assert len(client.get(base + "/export/history?reviewer=fixture-human").text.splitlines()) == 1
        for answer in resumed["groups"][0]["answers"][1:]:
            assert (
                client.post(base + "/answers/" + answer["id"], json=request(answer).model_dump()).status_code
                == 200
            )
        assert client.post(base + "/reveal", json={"reviewer": "fixture-human"}).status_code == 200
        result = client.get(base + "/export/labels?reviewer=fixture-human")
        assert "practice-labels.jsonl" in result.headers["content-disposition"]
        labels = [json.loads(line) for line in result.text.splitlines()]
        assert len(labels) == 5 and all(label["evaluation_kind"] == "practice" for label in labels)


def test_formal_labels_join_original_hashes_without_mutating_raw(tmp_path, monkeypatch):
    _, service, path = formal(tmp_path, monkeypatch)
    view = service.create(Start(run_id=path.name, reviewer="fixture-human"))
    for group in view["groups"]:
        for a in group["answers"]:
            service.save(view["id"], a["id"], request(a, points={"p1": "correct"}, citation_grade="correct"))
    service.reveal(view["id"], "fixture-human")
    with service.connect() as db:
        session, snapshot = service.session(view["id"], "fixture-human", db)
        labels = service.labels(session, snapshot, service.states(db, view["id"]))
    merged = merge(snapshot["raw_rows"], labels)
    assert len(merged) == 75 and all(r["human_accuracy"] == 1 for r in merged)
    assert all(r["human_judgment"]["rubric_score"] == 1 for r in merged)
    assert all(
        "human_accuracy" not in json.loads(f.read_text("utf-8")) for f in (path / "tasks").glob("*.json")
    )


def test_refusal_grading_stays_out_of_answerable_denominator(tmp_path, monkeypatch):
    from backend.review6 import Freeze
    from research.stage6_experiments import prepare
    import research.stage6_experiments as module
    from tests.test_stage6 import setup, body

    s, store, _, gold = setup(tmp_path)
    row = gold.listing()["items"][-1]
    gold.save(row["id"], body(row, decision="approve", scope_absence_confirmed=True), True)
    frozen = gold.freeze(Freeze(kind="refusal", reviewer="unit-fixture-human"))
    monkeypatch.setattr(module, "expansion_settings", lambda _: copy.copy(s))
    _, report, records = prepare(s, store, frozen["version_hash"])
    path = s.root / "research/stage6/runs" / report["campaign"]["plan_hash"]
    (path / "tasks").mkdir(parents=True)
    (path / "manifest.json").write_text(json.dumps(report["campaign"]), "utf-8")
    for mode in MODES:
        row = {
            "question_id": records[0]["id"],
            "question": records[0]["question"],
            "question_type": "unanswerable",
            "mode": mode,
            "repeat": 0,
            "answer": "[FIXTURE] Insufficient evidence.",
            "citations": [],
            "status": "success",
            "index_id": s.index_id,
        }
        (path / "tasks" / (mode + ".json")).write_text(json.dumps(row), "utf-8")
    service = AnswerReview(s)
    view = service.create(Start(run_id=path.name, reviewer="fixture-human"))
    for a in view["groups"][0]["answers"]:
        service.save(view["id"], a["id"], request(a, points={"p1": "correct"}))
    result = service.reveal(view["id"], "fixture-human")
    assert result["summary"]["dataset_kind"] == "refusal"
    assert all(m["n"] == 1 for m in result["summary"]["modes"].values())
    assert gold.listing()["progress"]["approved_answerable"] == 0
