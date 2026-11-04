"""Isolated fixtures only: reviews, provenance, budgets and recovery never call real models."""

import json
import shutil

import networkx as nx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.config import ROOT, Settings
from backend.expansion import BatchJournal, CachedBuildProvider, expansion_settings, authorize
from backend.main import create_app
from backend.models import ModelUnavailable
from backend.quality import ReviewDB, fingerprint, graph_snapshot, project_graph, quality_metrics, validate_qa
from backend.store import Store
from research.experiment_service import ExperimentService, campaign_plan, experiment_settings
from research.import_judgments import merge
from research.run_experiments import validate_scope
from scripts.audit_stage4 import ocr_risks
from tests.test_core import pdf_bytes


def fixture(tmp_path):
    s = Settings(root=ROOT, data_dir=tmp_path / "data")
    s.root = tmp_path
    (tmp_path / "config").mkdir()
    shutil.copyfile(ROOT / "config/terms.json", tmp_path / "config/terms.json")
    store = Store(s.data_dir)
    path = tmp_path / "source.pdf"
    path.write_bytes(pdf_bytes("Alpha beta gamma."))
    doc = store.register(path)
    store.parse_document(doc["id"])
    s.kg_scope = {"pages": [{"document_id": doc["id"], "page": 1}]}
    index = s.data_dir / "indexes" / s.index_id / s.index_id
    index.mkdir(parents=True)
    graph = nx.Graph()
    for name in ["Alpha", "Alpha Alias", "Beta"]:
        graph.add_node(name, entity_type="concept", description=name, source_id="chunk-one")
    graph.add_edge("Alpha", "Beta", description="rel1", source_id="chunk-one", keywords="connection")
    graph.add_edge("Alpha Alias", "Beta", description="rel2", source_id="chunk-one", keywords="connection")
    nx.write_graphml(graph, index / "graph_chunk_entity_relation.graphml")
    text = store.pages(doc["id"])[0]["text"]
    store.execute(
        "INSERT INTO chunk_sources VALUES (?,?,?,?,?,?,?)",
        (s.index_id, "chunk-one", doc["id"], 1, 1, "title", text),
    )
    root = tmp_path / "research"
    (root / "datasets").mkdir(parents=True)
    (root / "stage4").mkdir()
    q = {
        "id": "q1",
        "question": "What is Alpha?",
        "question_type": "fact",
        "reference_answer": "",
        "gold_evidence": [],
        "candidate_evidence": [],
        "review_status": "pending",
        "reviewer": "",
        "review_notes": "",
    }
    (root / "datasets/candidates.jsonl").write_text(json.dumps(q) + "\n", "utf-8")
    (root / "stage4/expansion_plan.json").write_text(json.dumps({"pages": s.kg_scope["pages"]}), "utf-8")
    return s, store, doc, text


def test_projection_unions_sources_and_keeps_raw(tmp_path):
    s, store, _, _ = fixture(tmp_path)
    snap = graph_snapshot(s, store)
    result = project_graph(snap["items"], [{"alias": "Alpha Alias", "canonical": "Alpha"}])
    assert result["changes"]["entities_after"] == 2 and result["changes"]["relations_after"] == 1
    assert len(result["edges"][0]["raw_members"]) == 2
    assert set(result["edges"][0]["descriptions"]) == {"rel1", "rel2"}
    assert graph_snapshot(s, store)["snapshot"] == snap["snapshot"]


@pytest.mark.parametrize(
    "rules",
    [
        [{"alias": "Alpha", "canonical": "Alpha Alias"}, {"alias": "Alpha Alias", "canonical": "Alpha"}],
        [{"alias": "none", "canonical": "Alpha"}],
        [{"alias": "Alpha", "canonical": "Alpha"}],
    ],
)
def test_alias_invalid_rules_rejected(tmp_path, rules):
    s, store, _, _ = fixture(tmp_path)
    with pytest.raises(ValueError):
        project_graph(graph_snapshot(s, store)["items"], rules)


def test_quality_metrics_only_decided_humans(tmp_path):
    s, store, _, _ = fixture(tmp_path)
    items = graph_snapshot(s, store)["items"]
    metrics = quality_metrics(items, {}, [])
    assert all(
        metrics[k] is None
        for k in ["entity_accuracy", "relation_accuracy", "no_evidence_relation_ratio", "alias_conflict_rate"]
    )
    reviews = {"Alpha": {"label": "correct"}, "Beta": {"label": "uncertain"}}
    metrics = quality_metrics(items, reviews, [])
    assert (
        metrics["entity_accuracy"] == 1
        and metrics["entity_denominator"] == 1
        and metrics["entity_uncertain"] == 1
    )


def test_graph_review_persists_and_stale_snapshot_rejected(tmp_path):
    s, store, _, _ = fixture(tmp_path)
    with TestClient(create_app(s)) as client:
        snap = client.get("/api/quality/graph").json()
        payload = {
            "snapshot": snap["snapshot"],
            "item_id": "Alpha",
            "label": "correct",
            "reviewer": "unit-human-fixture",
        }
        assert client.post("/api/quality/graph/review", json=payload).status_code == 200
        assert ReviewDB(s.data_dir / "review.sqlite").reviews(snap["snapshot"])["Alpha"]["label"] == "correct"
        assert (
            client.post("/api/quality/graph/review", json={**payload, "snapshot": "changed"}).status_code
            == 409
        )
        assert client.get("/api/quality/export/graph").status_code == 200
        history = client.get("/api/quality/export/history")
        assert history.status_code == 200 and json.loads(history.text)["payload"]["item_id"] == "Alpha"


def test_alias_edits_are_append_only_and_raw_graph_unchanged(tmp_path):
    s, store, _, _ = fixture(tmp_path)
    before = graph_snapshot(s, store)
    with TestClient(create_app(s)) as client:
        body = {
            "snapshot": before["snapshot"],
            "alias": "Alpha Alias",
            "canonical": "Alpha",
            "reviewer": "fixture",
            "reason": "same evidenced concept",
        }
        assert client.post("/api/quality/aliases", json=body).status_code == 200
        snap = client.get("/api/quality/graph").json()
        assert snap["projection"]["changes"]["entities_after"] == 2
        assert (
            client.post(
                "/api/quality/aliases", json={**body, "alias": "Alpha", "canonical": "Alpha Alias"}
            ).status_code
            == 400
        )
    assert graph_snapshot(s, store)["snapshot"] == before["snapshot"]


def test_question_approval_requires_answer_and_exact_quote_and_revisions(tmp_path):
    s, store, doc, text = fixture(tmp_path)
    body = {
        "id": "q1",
        "question": "What is Alpha?",
        "question_type": "fact",
        "reference_answer": "Alpha",
        "gold_evidence": [],
        "review_status": "approved",
        "reviewer": "fixture",
        "review_notes": "checked",
    }
    with TestClient(create_app(s)) as client:
        assert client.post("/api/quality/questions/review", json=body).status_code == 400
        body["gold_evidence"] = [{"document_id": doc["id"], "page": 1, "quote": "fabricated"}]
        assert client.post("/api/quality/questions/review", json=body).status_code == 400
        body["gold_evidence"][0]["quote"] = text.strip()
        assert client.post("/api/quality/questions/review", json=body).status_code == 200
        exported = client.get("/api/quality/export/approved").text
        assert json.loads(exported)["gold_evidence"][0]["source_sha256"] == doc["sha256"]
        assert client.post("/api/quality/questions/review", json=body).status_code == 409
    assert (
        json.loads((s.root / "research/datasets/candidates.jsonl").read_text())["review_status"] == "pending"
    )


def test_unanswerable_cannot_be_approved_without_scoped_absence(tmp_path):
    s, store, _, _ = fixture(tmp_path)
    assert "absence_not_confirmed" in validate_qa(
        {"question_type": "unanswerable", "reference_answer": "insufficient"}, store
    )
    with TestClient(create_app(s)) as client:
        result = client.post(
            "/api/quality/questions/review",
            json={
                "id": "q1",
                "question": "Missing fact?",
                "question_type": "unanswerable",
                "reference_answer": "Insufficient evidence",
                "gold_evidence": [],
                "review_status": "approved",
                "reviewer": "fixture",
                "scope_absence_confirmed": True,
            },
        )
        assert result.status_code == 200
        assert result.json()["item"]["review_scope"] == fingerprint(
            sorted((p["document_id"], p["page"]) for p in s.kg_scope["pages"])
        )


def test_scope_uses_indexed_pages_not_all_uploaded_courses(tmp_path):
    s, store, doc, text = fixture(tmp_path)
    path = tmp_path / "unindexed.pdf"
    path.write_bytes(pdf_bytes("Another course."))
    store.register(path)
    store.execute(
        "INSERT INTO index_documents(index_id,document_id,status) VALUES (?,?,'ready')",
        (s.index_id, doc["id"]),
    )
    q = {
        "id": "q",
        "question_type": "fact",
        "gold_evidence": [{"document_id": doc["id"], "page": 1, "quote": text.strip()}],
    }
    assert len(validate_scope([q], store, s)) == 1
    q["gold_evidence"][0]["page"] = 2
    with pytest.raises(ValueError, match="范围"):
        validate_scope([q], store, s)


def test_ocr_risks_do_not_label_accuracy_or_confidence_as_truth():
    risk = ocr_risks(
        "CRF\nP(YIX) = exp\nx\ny\nz\n1\n2\nPage 90", {"possible_scan": True, "ocr_confidence_mean": 0.99}
    )
    assert {"formula", "diagram", "broken_lines", "repeated_header_footer"} <= risk.keys()
    assert "accuracy" not in risk


def test_journal_survives_restart_and_finished_batch_is_visible(tmp_path):
    path = tmp_path / "batches.sqlite"
    a = BatchJournal(path, "fixture")
    a.save("a", "complete", {"usage": {"api_calls": 1}})
    assert BatchJournal(path, "fixture").get("a")["status"] == "complete"
    assert BatchJournal(path, "other-index").get("a") is None


async def test_real_response_cache_reuses_success_across_process_instances(tmp_path):
    s = Settings(root=ROOT, data_dir=tmp_path)

    class LLM:
        events = []

        def __init__(self):
            self.calls = 0

        async def llm(self, *args, **kwargs):
            self.calls += 1
            return "fixture response"

    class Embedding:
        events = []

        def __init__(self):
            self.calls = 0

        async def embed(self, texts, **kwargs):
            self.calls += 1
            return np.asarray([[1.0, 2.0] for _ in texts])

    llm = LLM()
    embed = Embedding()
    provider = CachedBuildProvider(s, llm_client=llm, embedding_client=embed)
    assert await provider.llm("prompt") == "fixture response"
    fresh = CachedBuildProvider(s, llm_client=llm, embedding_client=embed)
    await fresh.llm("prompt")
    assert llm.calls == 1
    await fresh.embed(["one", "two", "one"])
    await fresh.embed(["two"])
    assert embed.calls == 1


def test_expansion_profile_never_inherits_old_enabled_flags_or_budgets():
    s = expansion_settings()
    assert not s.enabled and not s.embed_enabled
    assert s.llm_budget_id != "deepseek-kg-pilot-v1" and s.embed_budget_id != "bge-m3-pilot-20261030"
    assert s.index_id != Settings().index_id
    assert len(s.kg_scope["pages"]) == 40


def test_expansion_requires_new_grant_before_a_single_call(tmp_path, monkeypatch):
    from backend import expansion

    s = Settings(root=ROOT, data_dir=tmp_path)
    s.llm_authorization = tmp_path / "new-grant.json"
    monkeypatch.setattr(expansion, "plan", lambda *args: {"plan_hash": "fresh"})
    with pytest.raises(ModelUnavailable, match="第四阶段"):
        authorize(s, None, "build")


def test_experiment_requires_fresh_campaign_even_when_old_grant_exists(tmp_path):
    base = Settings(root=ROOT, data_dir=tmp_path)
    s = experiment_settings(base, 10, False)
    manifest = {"created_at": "fixture", "dataset_sha256": "gold-fixture"}
    campaign = campaign_plan(s, manifest)
    service = ExperimentService(s, Store(tmp_path), campaign)
    assert s.llm_budget_id != base.llm_budget_id and s.embed_budget_id != base.embed_budget_id
    with pytest.raises(ModelUnavailable, match="新授权"):
        service.authorize("query")


def test_judgments_must_match_frozen_answer_and_named_human():
    raw = [{"question_id": "q", "mode": "mix", "repeat": 0, "answer": "actual answer"}]
    with pytest.raises(ValueError, match="人工"):
        merge(raw, [{"question_id": "q", "mode": "mix", "repeat": 0}])
    assert merge(raw, [])[0].get("human_accuracy") is None


def test_unknown_failure_cost_stays_unknown_and_attempts_are_counted():
    from research.run_experiments import summarize

    rows = [
        {
            "mode": "mix",
            "status": "error",
            "elapsed_s": 1,
            "api_calls": 1,
            "input_tokens": None,
            "estimated_cost_by_currency": {"USD": None},
        }
    ]
    stats = summarize(rows)["mix"]
    assert stats["total_estimated_cost_by_currency"]["USD"] is None
    assert stats["total_api_calls"] == 1 and stats["total_input_tokens"] is None
    assert stats["latency_p95_s"] is None and stats["n_failed"] == 1


def test_writer_lock_rejects_concurrent_builder_and_releases(tmp_path):
    journal = BatchJournal(tmp_path / "writer.sqlite", "fixture")
    with journal.writer():
        with pytest.raises(ModelUnavailable, match="并发"):
            with journal.writer():
                pass
    with journal.writer():
        pass


async def test_official_expansion_checkpoint_resume_skip_and_reload(tmp_path, monkeypatch):
    import pymupdf
    from backend import expansion
    from backend.rag import RAGService
    from lightrag.utils_pipeline import make_custom_chunk_id
    from tests.test_official_lightrag import FixtureProvider

    s = Settings(root=ROOT, data_dir=tmp_path / "data")
    s.root = tmp_path
    (tmp_path / "config").mkdir()
    shutil.copyfile(ROOT / "config/terms.json", tmp_path / "config/terms.json")
    (tmp_path / "research/stage4").mkdir(parents=True)
    s.embed_dim, s.embed_model, s.llm_model = 32, "fixture-only", "fixture-only"
    docpdf = pymupdf.open()
    for i in range(3):
        docpdf.new_page().insert_text((40, 50), f"HMM and CRF are sequence models. Fixture page {i + 1}.")
    path = tmp_path / "three.pdf"
    docpdf.save(path)
    docpdf.close()
    store = Store(s.data_dir)
    doc = store.register(path)
    store.parse_document(doc["id"])
    s.kg_scope = {"pages": [{"document_id": doc["id"], "page": i} for i in range(1, 4)]}
    _, chunks = expansion.chunks_for(s, store, doc["id"])
    current = {
        "plan_hash": "fixture-only",
        "batches": [
            {
                "id": f"b{i}",
                "document_id": doc["id"],
                "chunk_ids": [make_custom_chunk_id(doc["id"], c["text"])],
            }
            for i, c in enumerate(chunks)
        ],
    }
    provider = FixtureProvider()
    monkeypatch.setattr(expansion, "authorize", lambda *args: current)
    monkeypatch.setattr(expansion, "seed_workspace", lambda *args: None)
    monkeypatch.setattr(
        expansion, "ExpansionService", lambda settings, db, **kwargs: RAGService(settings, db, provider)
    )
    result = await expansion.build(s, store, stop_after=1)
    assert result["status"] == "checkpoint"
    provider.fail = True
    with pytest.raises(Exception):
        await expansion.build(s, store)
    provider.fail = False
    with pytest.raises(ValueError, match="resume-failed"):
        await expansion.build(s, store)
    result = await expansion.build(s, store, resume_failed=True)
    assert result["official_reload_verified"] and result["entities"] == 2
    calls = len(provider.calls)
    await expansion.build(s, store)
    assert len(provider.calls) == calls
    assert len(store.rows("SELECT * FROM chunk_sources WHERE index_id=?", (s.index_id,))) == 3


async def test_five_mode_experiment_runner_writes_raw_and_resumes_without_calls(tmp_path, monkeypatch):
    import argparse
    from backend.rag import RAGService
    from research import run_experiments as runner
    from tests.test_official_lightrag import FixtureProvider

    s = Settings(root=ROOT, data_dir=tmp_path / "data")
    s.embed_dim, s.embed_model, s.llm_model = 32, "fixture-only", "fixture-only"
    provider = FixtureProvider()
    provider.attempts = 0
    store = Store(s.data_dir)
    path = tmp_path / "one.pdf"
    path.write_bytes(pdf_bytes("HMM and CRF are sequence models. Fixture data only."))
    doc = store.register(path)
    store.parse_document(doc["id"])
    s.kg_scope = {"pages": [{"document_id": doc["id"], "page": 1}]}
    service = RAGService(s, store, provider)
    await service.index(doc["id"])
    await service.close()
    record = {
        "id": "fixture-q",
        "question": "Compare HMM and CRF sequence models",
        "question_type": "comparison",
        "reference_answer": "HMM and CRF are sequence models.",
        "review_status": "approved",
        "reviewer": "unit-test-human-fixture",
        "reviewed_at": "fixture",
        "gold_evidence": [{"document_id": doc["id"], "page": 1, "quote": "HMM and CRF are sequence models."}],
    }
    dataset = tmp_path / "fixture.jsonl"
    dataset.write_text(json.dumps(record) + "\n", "utf-8")
    monkeypatch.setattr(runner, "Settings", lambda: s)
    monkeypatch.setattr(
        runner, "ExperimentService", lambda settings, db, campaign: RAGService(settings, db, provider)
    )
    args = argparse.Namespace(
        dataset=dataset,
        output=tmp_path / "run",
        modes=list(runner.MODES),
        repeats=1,
        seed=7,
        dry_run=False,
        allow_model_calls=True,
        profile="pilot",
    )
    await runner.run(args)
    rows = [json.loads(line) for line in (args.output / "raw.jsonl").read_text("utf-8").splitlines()]
    assert len(rows) == 5 and all(r["status"] == "success" and r["recall_at_k"] == 1 for r in rows)
    assert all(r["human_accuracy"] is None for r in rows)
    before = len(provider.calls)
    await runner.run(args)
    assert len(provider.calls) == before
