"""All judgments and model outputs here are explicit isolated test fixtures."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.quality import graph_snapshot
from backend.stage5 import review_metrics
from research.metrics import retrieval_metrics
from research.stage5_experiments import (
    RecordingTransport,
    check_formal,
    execute,
    make_campaign,
    settings_for,
    Service,
    run_lock,
)
from tests.test_stage4 import fixture
from backend.main import create_app
from backend.models import ModelUnavailable


def setup_review(tmp_path, monkeypatch):
    s, store, doc, text = fixture(tmp_path)
    from backend import stage5

    monkeypatch.setattr(stage5, "expansion_settings", lambda settings: settings)
    out = s.root / "research/stage5"
    out.mkdir()
    snap = graph_snapshot(s, store)
    for item in snap["items"]:
        item["risks"] = []
    snap.update(
        samples=[
            {"item_id": "Alpha", "kind": "entity", "sampling": "stratified_random"},
            {"item_id": "Beta", "kind": "entity", "sampling": "purposive_risk"},
        ],
        alias_items=[],
    )
    (out / "graph_audit.json").write_text(json.dumps(snap), "utf-8")
    row = {
        "id": "q1",
        "question": "What is Alpha?",
        "question_type": "fact",
        "difficulty": "medium",
        "reference_answer": "Alpha beta gamma.",
        "gold_evidence": [{"document_id": doc["id"], "page": 1, "quote": text.strip()}],
        "review_status": "pending",
        "set_id": "current40",
        "automatic_checks": [],
    }
    (out / "datasets.json").write_text(
        json.dumps({"current40": [row], "full891": [], "refusal": []}), "utf-8"
    )
    return s, store, snap, row


def test_partial_labels_persist_and_do_not_mix_sampling_frames(tmp_path, monkeypatch):
    s, store, snap, _ = setup_review(tmp_path, monkeypatch)
    with TestClient(create_app(s)) as client:
        result = client.post(
            "/api/stage5/graph/review",
            json={
                "snapshot": snap["snapshot"],
                "item_id": "Alpha",
                "label": "partial",
                "reviewer": "unit-fixture-human",
                "ocr_noise": False,
            },
        )
        assert result.status_code == 200
        g = client.get("/api/stage5/graph").json()
        assert g["metrics"]["stratified_random"]["entity_precision"] == 0
        assert g["metrics"]["stratified_random"]["entity_denominator"] == 1
        assert g["metrics"]["purposive_risk"]["entity_precision"] is None
        assert (
            client.post(
                "/api/stage5/graph/review",
                json={"snapshot": "stale", "item_id": "Alpha", "label": "correct", "reviewer": "fixture"},
            ).status_code
            == 409
        )
        assert client.get("/api/stage5/export/graph").status_code == 200


def test_question_difficulty_and_source_revision_persist(tmp_path, monkeypatch):
    s, _, _, row = setup_review(tmp_path, monkeypatch)
    payload = {
        k: row[k]
        for k in [
            "id",
            "set_id",
            "question",
            "question_type",
            "difficulty",
            "reference_answer",
            "gold_evidence",
        ]
    }
    payload.update(review_status="approved", reviewer="fixture-human", review_notes="test only")
    with TestClient(create_app(s)) as client:
        assert client.post("/api/stage5/questions/review", json=payload).status_code == 200
        exported = json.loads(client.get("/api/stage5/export/approved").text)
        assert (
            exported["id"] == "q1"
            and exported["difficulty"] == "medium"
            and exported["reviewer_kind"] == "human"
        )
        assert exported["gold_evidence"][0]["source_sha256"]
        assert json.loads(client.get("/api/stage5/export/approved_answerable").text)["id"] == "q1"
        assert client.get("/api/stage5/export/approved_refusal").text == ""
        assert client.post("/api/stage5/questions/review", json=payload).status_code == 409


def test_precision_missing_partial_uncertain_and_alias_scope():
    samples = [
        {"kind": "entity", "item_id": "a", "sampling": "stratified_random"},
        {"kind": "entity", "item_id": "b", "sampling": "stratified_random"},
        {"kind": "relation", "item_id": "c", "sampling": "purposive_risk"},
    ]
    labels = {
        "a": {"label": "correct"},
        "b": {"label": "partial"},
        "c": {"label": "uncertain", "evidence_supported": False},
    }
    m = review_metrics([], labels, samples)
    assert m["stratified_random"]["entity_precision"] == 0.5
    assert m["purposive_risk"]["relation_precision"] is None
    assert m["purposive_risk"]["no_evidence_relation_ratio"] == 1
    assert m["alias_merge_precision"] is None


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_invalid_metric_k_is_rejected(k):
    with pytest.raises(ValueError):
        retrieval_metrics([], ["gold"], k)


def test_empty_results_and_duplicate_gold_have_correct_denominators():
    assert retrieval_metrics([], ["gold"], 3)["recall_at_k"] == 0
    assert retrieval_metrics(["gold", "gold"], ["gold", "gold"], 3)["ndcg_at_k"] == 1
    assert all(v is None for v in retrieval_metrics(["a"], [], 3).values())


def test_formal_requires_human_fifteen_and_diverse_types():
    with pytest.raises(ValueError, match="15"):
        check_formal([])
    rows = [
        {"question_type": ["fact", "concept", "comparison"][i % 3], "reviewer_kind": "agent"}
        for i in range(15)
    ]
    with pytest.raises(ValueError, match="代理"):
        check_formal(rows)
    for row in rows:
        row["reviewer_kind"] = "human"
    check_formal(rows)


async def test_full_api_responses_are_recorded_and_keys_redacted(tmp_path):
    secret = "fixture-secret-never-log"

    def handler(request):
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": secret + " answer"}}], "usage": {"prompt_tokens": 2}},
        )

    transport = RecordingTransport(tmp_path, [secret], factory=lambda: httpx.MockTransport(handler))
    async with httpx.AsyncClient(transport=transport) as client:
        await client.post(
            "https://example.test/chat/completions",
            headers={"Authorization": "Bearer " + secret},
            json={"messages": [{"content": "fixture"}]},
        )
    raw = next(tmp_path.glob("*.json")).read_text("utf-8")
    assert secret not in raw and "Authorization" not in raw
    assert json.loads(raw)["response_json"]["choices"][0]["message"]["content"] == "[REDACTED] answer"


async def test_pause_resume_runs_each_mode_once_and_preserves_all_raw_rows(tmp_path):
    from backend.config import ROOT, Settings
    from backend.store import Store

    base = Settings(root=ROOT, data_dir=tmp_path / "data")
    s = settings_for(base, 5, False)
    questions = [
        {"id": "fixture", "question": "fixture question", "question_type": "fact", "gold_evidence": []}
    ]
    campaign = make_campaign(s, questions, ["naive", "local", "global", "hybrid", "mix"], 1, 42, "fixture")
    calls = []

    class Provider:
        def usage(self, op):
            return {"api_calls": 0, "input_tokens": 0, "output_tokens": 0}

    class FixtureService:
        provider = Provider()

        def __init__(self, *args):
            pass

        def authorize(self, action):
            pass

        async def query(self, q, mode):
            calls.append(mode)
            return {
                "answer": "[FIXTURE]",
                "data": {},
                "citations": [],
                "metadata": {},
                "operation_id": "fixture",
            }

        async def close(self):
            pass

    store = Store(s.data_dir)
    out = tmp_path / "run"
    await execute(s, store, questions, campaign, out, service_factory=FixtureService, max_jobs=2)
    assert len(calls) == 2
    (out / "STOP").write_text("test boundary pause", "utf-8")
    await execute(s, store, questions, campaign, out, service_factory=FixtureService)
    assert len(calls) == 2 and len((out / "raw.jsonl").read_text("utf-8").splitlines()) == 2
    (out / "STOP").unlink()
    rows = await execute(s, store, questions, campaign, out, service_factory=FixtureService)
    assert len(calls) == 5 and len(rows) == 5 and all(r["recall_at_k"] is None for r in rows)
    await execute(s, store, questions, campaign, out, service_factory=FixtureService)
    assert len(calls) == 5
    summary = json.loads((out / "summary.json").read_text("utf-8"))
    assert summary["refusal_modes"] == {} and len(summary["answerable_modes"]) == 5
    with run_lock(out):
        with pytest.raises(ModelUnavailable):
            with run_lock(out):
                pass


def test_stage5_service_rejects_old_grants_before_network(tmp_path):
    from backend.config import ROOT, Settings
    from backend.store import Store

    s = settings_for(Settings(root=ROOT, data_dir=tmp_path), 5, False)
    campaign = make_campaign(s, [{"id": "fixture"}], ["mix"], 1, 3, "fixture")
    service = Service(s, Store(tmp_path), campaign, tmp_path / "output")
    with pytest.raises(ModelUnavailable, match="第五阶段"):
        service.authorize("query")
    assert s.llm_budget_id.startswith("stage5-") and s.embed_budget_id.startswith("stage5-")


async def test_runner_exercises_all_five_official_retrieval_modes(tmp_path):
    from backend.config import ROOT, Settings
    from backend.store import Store
    from backend.rag import RAGService
    from tests.test_core import pdf_bytes
    from tests.test_official_lightrag import FixtureProvider

    s = Settings(root=ROOT, data_dir=tmp_path / "data")
    s.embed_dim, s.embed_model, s.llm_model = 32, "fixture-only", "fixture-only"
    provider = FixtureProvider()
    store = Store(s.data_dir)
    path = tmp_path / "fixture.pdf"
    path.write_bytes(pdf_bytes("HMM and CRF are sequence models. Fixture evidence only."))
    doc = store.register(path)
    store.parse_document(doc["id"])
    s.kg_scope = {"pages": [{"document_id": doc["id"], "page": 1}]}
    service = RAGService(s, store, provider)
    await service.index(doc["id"])
    await service.close()
    records = [
        {
            "id": "fixture-q",
            "question": "Compare HMM and CRF sequence models",
            "question_type": "comparison",
            "gold_evidence": [],
        }
    ]
    campaign = make_campaign(
        s, records, ["naive", "local", "global", "hybrid", "mix"], 1, 20261031, "fixture"
    )
    rows = await execute(
        s,
        store,
        records,
        campaign,
        tmp_path / "runner",
        service_factory=lambda cfg, db, *args: RAGService(cfg, db, provider),
    )
    assert len(rows) == 5 and all(r["status"] == "success" for r in rows)
    assert all(r["citations"] and r["citations"][0]["document_id"] == doc["id"] for r in rows)
    for row in rows:
        if row["mode"] == "naive":
            assert not row["retrieval"]["entities"]
        else:
            assert row["retrieval"]["entities"] and row["retrieval"]["relationships"]
