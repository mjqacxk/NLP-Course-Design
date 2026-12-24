"""Research isolation and application status contracts use temporary fixtures."""

import json

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.parsing import digest
from backend.text_baseline import TextBaseline
from research.corpus_snapshot import create_snapshot, load_snapshot, runtime_index
from tests.test_rectification import corpus


def test_research_snapshot_is_reusable_and_runtime_changes_are_isolated(tmp_path):
    settings, store, _, _, _, _ = corpus(tmp_path)
    baseline = TextBaseline.build(settings, store)
    folder, manifest = create_snapshot(settings, store, baseline)
    again, same = create_snapshot(settings, store)
    assert folder == again and manifest == same
    protected = {path: path.read_bytes() for path in folder.rglob("*") if path.is_file()}
    working = runtime_index(folder, tmp_path / "run")
    assert runtime_index(folder, tmp_path / "run") == working
    cache = working / settings.index_id / "kv_store_llm_response_cache.json"
    cache.write_text('{"fixture_cache":true}', encoding="utf-8")
    assert runtime_index(folder, tmp_path / "run") == working
    assert load_snapshot(folder) == manifest
    assert all(path.read_bytes() == content for path, content in protected.items())


def test_research_snapshot_and_runtime_reject_changed_graph(tmp_path):
    settings, store, _, _, _, _ = corpus(tmp_path)
    folder, _ = create_snapshot(settings, store, TextBaseline.build(settings, store))
    working = runtime_index(folder, tmp_path / "run")
    (working / settings.index_id / "graph_chunk_entity_relation.graphml").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="运行副本"):
        runtime_index(folder, tmp_path / "run")
    original = folder / "index" / settings.index_id / "graph_chunk_entity_relation.graphml"
    original.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="快照文件"):
        load_snapshot(folder)


def test_sealed_sources_do_not_follow_product_edits(tmp_path, monkeypatch):
    import copy
    import backend.expansion
    from research.controlled_experiments import ControlledService

    settings, store, _, _, _, _ = corpus(tmp_path)
    folder, manifest = create_snapshot(settings, store, TextBaseline.build(settings, store))
    monkeypatch.setattr(backend.expansion, "expansion_settings", lambda _: copy.copy(settings))
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/research").json()["research_snapshot"]["id"] == manifest["id"]
    service = ControlledService.__new__(ControlledService)
    service.testing = False
    rows = json.loads((folder / "sources.json").read_text("utf-8"))
    service.frozen_sources = {row["chunk_id"]: row for row in rows}
    source = rows[0]
    store.execute("UPDATE chunk_sources SET text='changed product text' WHERE chunk_id=?", (source["chunk_id"],))
    citation = service.sources({"chunks": [{"chunk_id": source["chunk_id"], "reference_id": "1"}]})[0]
    assert citation["text"] == source["text"] != "changed product text"
    assert citation["reference_id"] == "1" and "#page=" in citation["url"]
    assert load_snapshot(folder) == manifest


def test_product_and_research_report_same_model_availability(tmp_path):
    settings, store, _, _, _, _ = corpus(tmp_path)
    with TestClient(create_app(settings)) as client:
        status = client.get("/api/models/status").json()
        research = client.get("/api/research").json()
        health = client.get("/api/health").json()
        stats = client.get("/api/stats").json()
        assert status["services"] == research["runtime"]["services"] == health["services"]
        assert stats["model_ready"] == health["model_ready"] == status["graph_query_available"] is False
        assert status["semantic_search_available"] is False and status["semantic_search_reason"]
        assert research["models"]["llm"]["calls_enabled"] is False
        graph = settings.data_dir / "indexes" / settings.index_id / settings.index_id / "graph_chunk_entity_relation.graphml"
        graph.rename(graph.with_suffix(".saved"))
        changed = client.get("/api/models/status").json()
        assert changed["knowledge_graph"]["state"] == "incomplete"
        assert "graph_chunk_entity_relation.graphml" in changed["knowledge_graph"]["missing_files"]
        assert not changed["graph_query_available"]


def test_read_only_preview_does_not_create_research_snapshot(tmp_path, monkeypatch):
    import backend.expansion
    import copy

    settings, store, _, _, _, _ = corpus(tmp_path)
    monkeypatch.setattr(backend.expansion, "expansion_settings", lambda _: copy.copy(settings))
    with TestClient(create_app(settings)) as client:
        before = digest(store.path)
        preview = client.get("/api/research/plan").json()
        assert not (settings.data_dir / "research_snapshots").exists()
        assert digest(store.path) == before
        assert not preview["authorized"]


@pytest.mark.parametrize("status,finished", [
    ("success", True), ("model_error", True), ("pending", False),
    ("unknown", False), ("budget_stopped", False), ("cancelled", False),
])
def test_formal_progress_requires_all_tasks_to_finish(tmp_path, status, finished):
    from backend.answer_review import AnswerReview

    review = AnswerReview.__new__(AnswerReview)
    review.run_paths = lambda: [tmp_path / "fixture-run" / "manifest.json"]
    review.run_data = lambda _: ({"dataset_kind": "answerable", "methods": ["naive", "local"]},
                                [{}], [{"status": "success"}, {"status": status}], {}, True, 2)
    row = review.runs()[0]
    assert row["finished"] is finished
    assert row["total_answers"] == 2


def test_disabled_model_status_skips_expensive_authorization():
    from types import SimpleNamespace
    from backend.models import ModelUnavailable
    from backend.rag import RAGService

    service = RAGService.__new__(RAGService)
    service.index_status = lambda: {"state": "ready"}

    def disabled():
        raise ModelUnavailable("模型调用已关闭")

    def unnecessary(_):
        pytest.fail("Disabled service readiness should not hash and tokenize the authorization corpus")

    service.provider = SimpleNamespace(require=disabled)
    service.authorize = unnecessary
    assert service.query_availability() == (False, "模型调用已关闭")
