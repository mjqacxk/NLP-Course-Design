import json

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from backend.research_schema import evidence_groups
from backend.review6 import Freeze, content_of
from research.controlled_experiments import text_admission
from research.evidence_metrics import evidence_metrics
from tests.test_rectification import labels
from tests.test_stage6 import body, setup


def test_comparison_requires_both_sides_and_id_groups_survive_reorder():
    gold = [
        {"document_id": d, "page": p, "quote": t}
        for d, p, t in [("lm", 18, "next token"), ("w2v", 29, "context window"), ("w2v", 30, "diagram")]
    ]
    research = {"point_evidence_id_groups": {"p3": [["lm:18"], ["w2v:29", "w2v:30"]]}}
    chunks = [
        {"document_id": e["document_id"], "page_start": e["page"], "page_end": e["page"], "text": e["quote"]}
        for e in gold
    ]
    assert not evidence_metrics(chunks[1:], {"gold_evidence": gold, "research": research})[
        "structural_evidence_complete"
    ]
    assert evidence_metrics([chunks[0], chunks[2]], {"gold_evidence": gold[::-1], "research": research})[
        "structural_evidence_complete"
    ]
    assert not evidence_metrics(chunks[:1], {"gold_evidence": gold, "research": research})[
        "structural_evidence_complete"
    ]


@pytest.mark.parametrize("mask", range(8))
def test_and_or_evidence_truth_table(mask):
    gold = [{"document_id": "doc", "page": i + 1, "quote": f"fact {i}"} for i in range(3)]
    question = {"gold_evidence": gold, "research": {
        "point_evidence_id_groups": {"p1": [["doc:1"], ["doc:2", "doc:3"]]},
    }}
    chunks = [{"document_id": "doc", "page_start": e["page"], "page_end": e["page"], "text": e["quote"]}
              for i, e in enumerate(gold) if mask & (1 << i)]
    result = evidence_metrics(chunks, question)
    assert result["structural_evidence_complete"] == bool(mask & 1 and mask & 6)
    assert result["necessary_evidence_coverage"] == (bool(mask & 1) + bool(mask & 6)) / 2


@pytest.mark.parametrize("weight", [0, 11, True, "1", 1.5])
def test_point_weight_rejects_out_of_range_or_coerced_values(weight):
    from pydantic import ValidationError
    from backend.review6 import Point

    with pytest.raises(ValidationError):
        Point(id="p1", text="required fact", weight=weight)


@pytest.mark.parametrize("groups", [[[]], [["d:1", "d:1"]], [["d:1"], ["d:1"]], [["deleted:9"]]])
def test_invalid_source_groups_rejected(groups):
    with pytest.raises(ValueError, match="空组、重复项或已删除来源"):
        evidence_groups({"point_evidence_id_groups": {"p1": groups}}, [{"document_id": "d", "page": 1}])


def test_duplicate_approval_and_index_text_admission(tmp_path):
    _, _, _, gold = setup(tmp_path)
    row = gold.listing()["items"][0]
    research = labels().model_dump()
    research.update(
        image_support="supported", index_support="insufficient", evidence_types=["single", "diagram"]
    )
    first = gold.save(row["id"], body(row, decision="approve", research=research), True)
    second = gold.save(first["id"], body(first, decision="approve"), True)
    assert first["revision"] == second["revision"] == 1
    assert text_admission([second]) == [second["id"]]
    assert (
        text_admission([{**second, "research": {**second["research"], "index_support": "sufficient"}}]) == []
    )


def test_new_approval_requires_independent_image_and_index_checks(tmp_path):
    _, _, _, gold = setup(tmp_path)
    path = gold.directory / "materials.json"
    material = json.loads(path.read_text("utf-8"))
    material["items"][0]["research"] = labels().model_dump()
    path.write_text(json.dumps(material), "utf-8")
    row = gold.listing()["items"][0]
    with pytest.raises(ValueError, match="分别核对"):
        gold.save(
            row["id"],
            body(
                row,
                decision="approve",
                research={
                    **row["research"],
                    "point_evidence_id_groups": None,
                    "index_support": None,
                },
            ),
            True,
        )
    assert gold.listing()["items"][0]["revision"] == 0


def test_text_subset_cannot_count_figure_only_gold_and_old_snapshot_is_immutable(tmp_path):
    _, _, _, gold = setup(tmp_path)
    for index, row in enumerate(gold.listing()["items"][:-1]):
        research = labels(["definition", "principle", "comparison"][index % 3]).model_dump()
        research["index_support"] = "insufficient" if index == 0 else "sufficient"
        gold.save(row["id"], body(row, decision="approve", research=research), True)
    frozen = gold.freeze(Freeze(reviewer="unit-fixture-human"))
    with pytest.raises(ValueError, match="至少15"):
        gold.freeze(Freeze(reviewer="unit-fixture-human", text_only=True))
    first = gold.listing()["items"][0]
    gold.save(first["id"], body(first, reference_answer="new local edit"))
    from research.stage6_experiments import load_frozen

    _, original = load_frozen(gold.s.root, frozen["version_hash"])
    assert original[0]["reference_answer"] != "new local edit"
    assert gold.listing()["items"][0]["review_status"] == "pending"


def test_unfrozen_research_plan_and_history_are_read_only(tmp_path, monkeypatch):
    s, _, _, gold = setup(tmp_path)
    evidence = s.root / "research/deepseek/runs/historic-fixture"
    evidence.mkdir(parents=True)
    (evidence / "retrieval.json").write_text(
        json.dumps(
            {
                "results": [
                    {
                        "question": "Fixture question",
                        "mode": "mix",
                        "index_id": s.index_id,
                        "mechanism_verified": True,
                        "status": "passed",
                        "answer": "Saved fixture",
                    }
                ]
            }
        ),
        "utf-8",
    )

    async def forbid_provider(*args, **kwargs):
        pytest.fail("Unexpected external network request")

    monkeypatch.setattr(httpx.AsyncClient, "send", forbid_provider)
    with TestClient(create_app(s)) as client:
        before = [(p, p.read_bytes()) for p in s.data_dir.glob("*.sqlite")]
        summary = client.get("/api/research").json()
        assert summary["history"]["count"] == summary["history"]["passed"] == 1
        assert summary["history"]["accuracy"] is None and summary["formal"] == []
        assert client.get("/api/review", follow_redirects=False).headers["location"] == "/#review"
        assert client.get("/api/research/diagnostics").json()["results"][0]["answer"] == "Saved fixture"
        preview = client.get("/api/research/plan").json()
        assert not preview["authorized"] and not preview["dataset"]["frozen"]
        assert len(preview["retrieval"]["official_modes"]) == 5
        assert preview["budget"]["tasks"] == 120
        assert preview["dataset"]["eligible_answerable"] == 0
        assert preview["preview_hash"] == client.get("/api/research/plan").json()["preview_hash"]
        assert client.post("/api/stage6/freeze", json={"reviewer": " ", "text_only": True}).status_code == 400
        assert all(p.read_bytes() == raw for p, raw in before)
        assert all(row["revision"] == 0 for row in gold.listing()["items"])
        assert content_of(gold.listing()["items"][0])["research"] is None
