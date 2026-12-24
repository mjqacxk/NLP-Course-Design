"""Research validity contracts, isolated fixtures only; no production approvals or network."""

import copy
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from nano_vectordb import NanoVectorDB

from backend.main import create_app
from backend.text_baseline import TextBaseline, rrf, tokens, pack_chunks
from backend.research_schema import ResearchLabels, EXPOSURES, validate_labels
from backend.research_evidence import EvidenceReview, Correction
from backend.models import ModelUnavailable
from backend.parsing import digest
from backend.review6 import Freeze
from research.evidence_metrics import evidence_metrics
from research.paired_analysis import paired_analysis, agreement
from research.controlled_experiments import plan, execute, task_summary, failure_status, ControlledService
from tests.test_stage6 import setup, body


def corpus(tmp_path):
    s, store, doc, gold = setup(tmp_path)
    source = s.data_dir / "indexes" / s.index_id / s.index_id / "vdb_chunks.json"
    vector = np.zeros(s.embed_dim, dtype=np.float32)
    vector[0] = 1
    db = NanoVectorDB(s.embed_dim, storage_file=str(source))
    chunk = store.rows("SELECT * FROM chunk_sources WHERE index_id=?", (s.index_id,))[0]
    db.upsert([{"__id__": chunk["chunk_id"], "content": chunk["text"], "__vector__": vector}])
    db.save()
    return s, store, doc, gold, source, vector


def labels(content_type="definition"):
    return ResearchLabels(
        content_type=content_type,
        evidence_types=["single"],
        split="development",
        split_basis="isolated test fixture",
        exposures={key: None for key in EXPOSURES},
        text_sufficiency="sufficient",
        image_support="supported",
        index_support="sufficient",
        classification_confirmed=True,
        point_evidence_groups={"p1": [[0]]},
    )


def prepared(tmp_path, monkeypatch):
    s, store, _, gold, _, _ = corpus(tmp_path)
    for i, row in enumerate(gold.listing()["items"][:-1]):
        research = labels(["definition", "principle", "comparison"][i % 3])
        gold.save(row["id"], body(row, decision="approve", research=research.model_dump()), True)
    frozen = gold.freeze(Freeze(reviewer="unit-fixture-human"))
    import research.controlled_experiments as module

    monkeypatch.setattr(module, "expansion_settings", lambda _: copy.copy(s))
    cfg, campaign, records = plan(s, store, frozen["version_hash"])
    return cfg, store, campaign, records


def test_eight_method_manifest_drives_blind_scoring_and_exports(tmp_path, monkeypatch):
    from backend.quality import fingerprint
    from research.controlled_experiments import METHODS, write

    settings, _, campaign, records = prepared(tmp_path, monkeypatch)
    run = settings.root / "research/rectification/runs" / campaign["plan_hash"]
    write(run / "manifest.json", campaign)
    first = records[0]
    for method in METHODS:
        key = fingerprint([first["id"], method, 0])[:24]
        write(run / "tasks" / (key + ".json"), {
            "question_id": first["id"], "mode": method, "repeat": 0, "task_id": key,
            "question": first["question"], "status": "success", "index_id": settings.index_id,
            "answer": "Fixture answer", "citations": [], "elapsed_s": 123,
        })
    review = "/api/answer-review"
    owner = {"reviewer": "isolated-fixture"}
    with TestClient(create_app(settings)) as client:
        run_info = client.get(review + "/runs").json()[0]
        assert run_info["method_count"] == 8 and run_info["total_answers"] == len(records) * 8
        view = client.post(review + "/sessions", json={**owner, "run_id": run.name}).json()
        base = f"{review}/sessions/{view['id']}"
        group = next(g for g in view["groups"] if g["question_id"] == first["id"])
        assert [a["label"] for a in group["answers"]] == list("ABCDEFGH")
        assert all("mode" not in a and "elapsed_s" not in a for a in group["answers"])
        assert client.get(base, params=owner).json()["groups"] == view["groups"]
        assert client.get(base + "/export/scored", params=owner).status_code == 400
        assert client.post(base + "/reveal", json=owner).status_code == 400
        for answer in group["answers"]:
            response = client.post(base + "/answers/" + answer["id"], json={
                **owner, "revision": 0, "answer_sha256": answer["answer_sha256"], "action": "submit",
                "scores": {"points": {p["id"]: "correct" for p in group["scoring_points"]},
                           "evidence_support": "unsupported", "citation_grade": "incorrect",
                           "retrieval_sufficiency": "insufficient"},
            })
            assert response.status_code == 200, response.text
        revealed = client.post(base + "/reveal", json=owner).json()
        assert set(revealed["summary"]["modes"]) == set(METHODS)
        exported = client.get(base + "/export/scored", params=owner)
        rows = [json.loads(line) for line in exported.text.splitlines()]
        assert len(rows) == len(records) * 8
        assert {r["mode"] for r in rows if r["human_judgment"]} == set(METHODS)
        assert sum(r["status"] == "not_run" for r in rows) == (len(records) - 1) * 8
        stats = client.get(f"/api/research/formal/{run.name}").json()
        assert stats["planned_methods"] == list(METHODS)
        assert all(m["planned"] == len(records) and m["states"]["success"] == 1 for m in stats["methods"].values())
        labels = tmp_path / "fixture-labels.jsonl"
        labels.write_text(client.get(base + "/export/labels", params=owner).text, encoding="utf-8")

    from research.report_controlled import report

    summary = report(run, tmp_path / "fixture-report", labels, root=settings.root)
    assert summary["methods"] == list(METHODS) and summary["human_labels"] == 8
    assert all(m["states"]["not_run"] == len(records) - 1 for m in summary["reliability"].values())


def test_same_corpus_bm25_bge_rrf_and_reload_reuse_exact_vectors(tmp_path):
    s, store, _, _, file, vector = corpus(tmp_path)
    original = digest(file)
    index = TextBaseline.build(s, store)
    assert index.manifest["model_calls"] == 0
    assert digest(index.folder / "vectors.json") == original == digest(file)
    for method in ["bm25", "bge", "hybrid_text"]:
        assert index.retrieve("Alpha gamma", method, vector)[0]["chunk_id"] == "chunk-one"
    assert TextBaseline.build(s, store).manifest == index.manifest
    assert not (s.data_dir / "llm_usage.sqlite").exists()


def test_rrf_deduplicates_and_ties_are_deterministic():
    assert rrf(["a", "a", "b"], ["b", "a"]) == ["a", "b"]
    assert "注意" in tokens("[SOURCE document=secret pages=1-1] 自注意力 BERT")
    assert "secret" not in tokens("[SOURCE document=secret pages=1-1] 自注意力 BERT")


def test_baseline_refuses_mismatched_chunk_text_or_scope(tmp_path):
    s, store, _, _, _, _ = corpus(tmp_path)
    store.execute("UPDATE chunk_sources SET text='changed' WHERE index_id=?", (s.index_id,))
    with pytest.raises(ValueError, match="文本"):
        TextBaseline.build(s, store)


def test_packing_keeps_complete_evidence_and_honors_budget():
    rows = [{"chunk_id": "a", "text": "Alpha " * 100}, {"chunk_id": "b", "text": "Beta"}]
    selected, audit = pack_chunks(rows, 5)
    assert [r["chunk_id"] for r in selected] == ["b"] and audit["context_tokens"] <= 5
    assert audit["skipped_chunk_ids"] == ["a"]


def test_page_hit_is_not_literal_or_necessary_evidence_coverage():
    q = {
        "gold_evidence": [{"document_id": "d", "page": 1, "quote": "necessary fact"}],
        "research": {"point_evidence_groups": {"p1": [[0]]}},
    }
    result = evidence_metrics(
        [{"document_id": "d", "page_start": 1, "page_end": 1, "text": "wrong paragraph"}], q
    )
    assert result["recall_at_k"] == 1 and result["precision_at_k"] == 1 / 8
    assert result["returned_precision_at_k"] == 1
    assert result["evidence_recall"] == result["necessary_evidence_coverage"] == 0
    assert result["evidence_sufficiency"] is None


def test_multihop_coverage_requires_every_annotated_step():
    q = {
        "gold_evidence": [
            {"document_id": "d", "page": 1, "quote": "fact A"},
            {"document_id": "d", "page": 2, "quote": "fact B"},
        ],
        "research": {
            "evidence_types": ["multi_hop"],
            "human_necessity_confirmed": True,
            "reasoning_steps": [{"evidence_indices": [0]}, {"evidence_indices": [1]}],
            "point_evidence_groups": {"p1": [[0], [1]]},
        },
    }
    result = evidence_metrics([{"document_id": "d", "page_start": 1, "page_end": 1, "text": "fact A"}], q)
    assert result["multi_hop_evidence_coverage"] == result["necessary_evidence_coverage"] == 0.5


def test_strict_multihop_rejects_just_cross_chapter_or_missing_dependence():
    value = labels().model_dump()
    value.update(evidence_types=["cross_chapter", "multi_hop"])
    with pytest.raises(ValueError, match="至少两步"):
        validate_labels(
            value, [{"document_id": "d", "page": 1}, {"document_id": "d", "page": 2}], [{"id": "p1"}]
        )
    value.update(
        reasoning_steps=[
            {
                "id": "s1",
                "fact": "A",
                "intermediate_conclusion": "B",
                "evidence_indices": [0],
                "depends_on": [],
                "removal_breaks_answer": True,
            },
            {
                "id": "s2",
                "fact": "C",
                "intermediate_conclusion": "D",
                "evidence_indices": [1],
                "depends_on": ["s1"],
                "removal_breaks_answer": True,
            },
        ],
        final_conclusion="D",
        human_necessity_confirmed=True,
    )
    validate_labels(value, [{"document_id": "d", "page": 1}, {"document_id": "d", "page": 2}], [{"id": "p1"}])
    value["reasoning_steps"][1]["depends_on"] = []
    with pytest.raises(ValueError, match="依赖"):
        validate_labels(
            value, [{"document_id": "d", "page": 1}, {"document_id": "d", "page": 2}], [{"id": "p1"}]
        )


def test_unknown_exposure_cannot_be_certified_as_held_out():
    value = labels().model_dump()
    value["split"] = "held_out"
    with pytest.raises(ValueError, match="独立测试"):
        validate_labels(value, [{"document_id": "d", "page": 1}], [{"id": "p1"}])


def test_human_verification_status_cannot_freeze_as_gold(tmp_path):
    _, _, _, gold = setup(tmp_path)
    row = gold.listing()["items"][0]
    decision = body(row, decision="approve")
    decision.decision = "verify"
    result = gold.save(row["id"], decision, True)
    assert result["review_status"] == "verification_needed"
    assert gold.listing()["progress"]["approved_answerable"] == 0


def test_paired_bootstrap_uses_questions_not_repeats_and_keeps_missing():
    rows = [
        {"question_id": "q1", "mode": "hybrid_text", "rubric_score": 0.5},
        {"question_id": "q1", "mode": "mix", "rubric_score": 1},
        {"question_id": "q1", "mode": "mix", "rubric_score": 0.5},
        {"question_id": "q2", "mode": "mix", "rubric_score": None},
    ]
    report = paired_analysis(rows, draws=100)
    assert report["comparisons"]["mix"]["paired_n"] == 1
    assert report["comparisons"]["mix"]["mean_difference"] == 0.25
    assert (
        report["comparisons"]["mix"]["ci95"] is None
    )  # One independent question cannot estimate uncertainty.


def test_ordinal_agreement_handles_single_category_and_no_common_labels():
    a = [{"question_id": "q", "mode": "mix", "repeat": 0, "point_scores": {"p": "correct"}}]
    assert agreement(a, a)["weighted_kappa"] is None
    assert agreement(a, a)["exact_agreement"] == 1
    assert agreement(a, [])["n_points"] == 0
    b = [{**a[0], "point_scores": {"p": "incorrect"}}]
    assert agreement(a, b)["weighted_kappa"] == 0


def test_ocr_interventions_preserve_original_and_need_human_image_check(tmp_path):
    s, store, doc, _ = setup(tmp_path)
    service = EvidenceReview(s, store)
    row = service.pages("all")[0]
    request = Correction(
        reviewer="unit-fixture-human",
        revision=0,
        original_sha256=row["original_sha256"],
        kind="formula_layout",
        revised_text="fixed",
        status="human_approved",
        reason="image",
    )
    with pytest.raises(ValueError, match="原图"):
        service.save(doc["id"], 1, request)
    request.original_image_checked = True
    saved = service.save(doc["id"], 1, request)
    assert saved["intervention"] == "text_correction"
    assert store.pages(doc["id"])[0]["text"] == row["original_text"]
    with TestClient(create_app(s)) as client:
        assert len(client.get("/api/research-evidence/variants/text_correction").json()["records"]) == 1
        assert client.get("/api/research-evidence/variants/information_addition").json()["records"] == []


def test_new_plan_covers_eight_methods_same_index_and_never_enables_calls(tmp_path, monkeypatch):
    s, store, campaign, records = prepared(tmp_path, monkeypatch)
    assert campaign["planned_tasks"] == 120 and len(campaign["methods"]) == 8
    assert campaign["expected_llm_requests_without_retries"] == 180
    assert not s.enabled and not s.embed_enabled
    assert s.llm_budget_id.startswith("rectification-")
    service = ControlledService(s, store, campaign, tmp_path / "requests")
    assert campaign["llm_caps"] == service.provider.llm_client.ledger.caps
    with pytest.raises(ModelUnavailable, match="新授权"):
        service.authorize("query")
    assert len(records) == 15


async def test_runner_keeps_failed_unknown_budget_tasks_and_resumes_only_safe_tasks(tmp_path, monkeypatch):
    s, store, campaign, records = prepared(tmp_path, monkeypatch)
    calls = []

    class Usage:
        def usage(self, operation):
            return {"api_calls": 0, "input_tokens": 0, "output_tokens": 0}

    class FixtureService:
        provider = Usage()

        def __init__(self, *args):
            pass

        def authorize(self, action):
            pass

        async def query(self, question, mode):
            calls.append((question, mode))
            if len(calls) == 1:
                raise TimeoutError("fixture timeout")
            return {"answer": "[FIXTURE]", "citations": [], "retrieval": {}, "operation_id": "fixture"}

        async def close(self):
            pass

    output = tmp_path / "isolated-results"
    rows = await execute(s, store, records, campaign, output, service_factory=FixtureService, max_jobs=2)
    assert len(rows) == 120 and sum(r["status"] == "timeout" for r in rows) == 1
    assert sum(r["status"] == "pending" for r in rows) == 118
    await execute(s, store, records, campaign, output, service_factory=FixtureService)
    assert len(calls) == 120
    await execute(s, store, records, campaign, output, service_factory=FixtureService)
    assert len(calls) == 120
    report = json.loads((output / "summary.json").read_text("utf-8"))
    assert sum(m["planned"] for m in report["methods"].values()) == 120
    assert sum(m["scorable"] for m in report["methods"].values()) == 119


def test_task_denominators_and_failure_classification():
    result = task_summary(
        [{"mode": "mix", "status": s} for s in ["success", "unknown", "budget_stopped", "cancelled"]]
    )["mix"]
    assert (
        result["planned"] == 4 and result["completion_rate"] == 0.25 and result["planned_score_missing"] == 4
    )
    assert result["quality_valid_n"] == 0 and result["unknown_tasks"] == 1
    assert failure_status(ModelUnavailable("预算不足")) == "budget_stopped"


def test_common_context_preserves_whole_graph_records_and_exact_token_cap():
    import tiktoken
    from research.controlled_experiments import pack_context

    graph = {"entities": [{"id": "Attention", "description": "注意力机制" * 100}, {"id": "BERT"}]}
    chunks = [{"chunk_id": str(i), "text": "[SOURCE document=d pages=1-1]\n课程证据" * 5} for i in range(8)]
    selected, context, text, audit = pack_context(chunks, graph, 200, 8)
    assert len(tiktoken.get_encoding("cl100k_base").encode(context + "\n\n" + text)) <= 200
    assert json.loads(text)["entities"] == [{"id": "BERT"}]
    assert all(c in chunks for c in selected)
    assert audit["omitted_graph_records"] == 1


def test_missing_point_evidence_groups_cannot_be_approved():
    value = labels().model_dump()
    with pytest.raises(ValueError, match="每个有来源"):
        validate_labels(value, [{"document_id": "d", "page": 1}], [{"id": "p2", "evidence_indices": [0]}])


def test_new_gold_plan_endpoint_uses_eight_method_protocol(tmp_path, monkeypatch):
    s, _, campaign, _ = prepared(tmp_path, monkeypatch)
    with TestClient(create_app(s)) as client:
        response = client.get("/api/stage6/plan/" + campaign["dataset_version"])
        assert response.status_code == 200
        payload = response.json()
        assert payload["protocol"] == "course-evaluation-v2"
        assert payload["campaign"]["methods"] == list(campaign["methods"])
        assert payload["campaign"]["planned_tasks"] == 120


def test_independent_raters_and_adjudication_keep_original_grades(tmp_path, monkeypatch):
    from tests.test_answer_review import formal, request
    from backend.answer_review import Start

    s, service, path = formal(tmp_path, monkeypatch)
    sessions = []
    for name, grade in [("fixture-human", "correct"), ("fixture-second-human", "incorrect")]:
        view = service.create(Start(reviewer=name, run_id=path.name))
        for group in view["groups"]:
            for answer in group["answers"]:
                req = request(answer, points={"p1": grade}, citation_grade="correct")
                req.reviewer = name
                service.save(view["id"], answer["id"], req)
        service.reveal(view["id"], name)
        sessions.append(view["id"])
    with TestClient(create_app(s)) as client:
        endpoint = "/api/answer-review/sessions/" + sessions[0]
        result = client.get(endpoint + "/agreement?reviewer=fixture-human").json()
        assert result["independent_human_raters"] == 2
        comparison = result["comparisons"][0]
        assert comparison["n_points"] == 75 and comparison["exact_agreement"] == 0
        item = comparison["disagreements"][0]
        body = {k: item[k] for k in ["question_id", "mode", "repeat", "point_id"]}
        body.update(
            reviewer="fixture-human",
            other_session_id=sessions[1],
            labels_sha256=comparison["labels_sha256"],
            final_grade="partial",
            reason="[FIXTURE] adjudication test only",
        )
        assert client.post(endpoint + "/adjudicate", json=body).status_code == 200
        after = client.get(endpoint + "/agreement?reviewer=fixture-human").json()
        assert after["comparisons"][0]["labels_sha256"] == comparison["labels_sha256"]
        assert len(after["adjudications"]) == 1


async def test_all_eight_retrievers_use_real_official_core_or_text_index_and_one_generator(tmp_path):
    from backend.rag import RAGService
    from backend.config import ROOT, Settings
    from backend.store import Store
    from tests.test_core import pdf_bytes
    from tests.test_official_lightrag import FixtureProvider
    from research.controlled_experiments import SYSTEM, METHODS
    import re

    s = Settings(root=ROOT, data_dir=tmp_path / "data")
    s.embed_dim, s.embed_model, s.llm_model = 32, "fixture-only", "fixture-only"
    provider = FixtureProvider()
    store = Store(s.data_dir)
    path = tmp_path / "fixture.pdf"
    path.write_bytes(pdf_bytes("HMM and CRF are sequence models. Fixture evidence only."))
    doc = store.register(path)
    store.parse_document(doc["id"])
    s.kg_scope = {"pages": [{"document_id": doc["id"], "page": 1}]}
    original = RAGService(s, store, provider)
    await original.index(doc["id"])
    calls = []

    class Generator:
        async def llm(self, prompt, system_prompt):
            calls.append(system_prompt)
            source = re.search(r"\[SOURCE[^\]]+\]", prompt)
            return "[FIXTURE] sequence models. " + source[0] if source else "课程资料中证据不足"

    class Embedding:
        async def embed(self, values):
            return await provider.embed(values)

    provider.llm_client, provider.embedding = Generator(), Embedding()
    await original.close()
    from research.corpus_snapshot import create_snapshot, load_snapshot, runtime_index

    snapshot_folder, snapshot = create_snapshot(s, store, TextBaseline.build(s, store))
    index = s.data_dir / "indexes" / s.index_id
    original_files = {file: digest(file) for file in index.rglob("*") if file.is_file()}
    service = ControlledService.__new__(ControlledService)
    service.__dict__.update(original.__dict__)
    service.instance = None
    service.testing = False
    service.s.research_working_dir = runtime_index(snapshot_folder, tmp_path / "fixture-run")
    service.frozen_sources = {row["chunk_id"]: row for row in json.loads((snapshot_folder / "sources.json").read_text("utf-8"))}
    service.authorize = lambda action: None
    service.text = TextBaseline.build(s, store)
    service.loaded_index = {"text_index_id": service.text.manifest["id"], "fixture": True}
    try:
        for method in METHODS:
            result = await service.query("Compare HMM and CRF sequence models", method)
            assert result["citations"] and result["citations"][0]["document_id"] == doc["id"]
            if method == "naive":
                assert not result["retrieval"]["data"]["entities"]
            elif method in ["local", "global", "hybrid", "mix"]:
                assert result["retrieval"]["data"]["entities"]
        assert calls == [SYSTEM] * 8
        assert all(digest(file) == checksum for file, checksum in original_files.items())
        assert load_snapshot(snapshot_folder) == snapshot
    finally:
        await service.close()
    assert runtime_index(snapshot_folder, tmp_path / "fixture-run") == service.s.research_working_dir
    assert load_snapshot(snapshot_folder) == snapshot
    assert all(digest(file) == checksum for file, checksum in original_files.items())
