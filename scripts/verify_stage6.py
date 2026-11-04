"""Read-only source/model-usage audit and local HTTP checks; never labels or calls models."""

import collections
import hashlib
import json
import sqlite3
import sys
from importlib.metadata import version
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
import networkx as nx
import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import Settings
from backend.expansion import expansion_settings
from backend.parsing import digest
from backend.review6 import ReviewService
from backend.answer_review import AnswerReview
from backend.store import Store, now


def main():
    s = Settings()
    store = Store(s.data_dir)
    service = ReviewService(s, store)
    baseline = json.loads((service.directory / "baseline.json").read_text("utf-8"))
    modified = [
        name
        for name, checksum in baseline["files"].items()
        if not (s.root / name).is_file() or digest(s.root / name) != checksum
    ]
    ledgers = {}
    for name, table, column in [
        ("llm_usage.sqlite", "requests", "campaign"),
        ("embedding_usage.sqlite", "attempts", "budget_id"),
    ]:
        with sqlite3.connect(f"file:{(s.data_dir / name).as_posix()}?mode=ro", uri=True) as db:
            ledgers[name] = dict(db.execute(f"SELECT {column},COUNT(*) FROM {table} GROUP BY {column}"))
    env_same = digest(s.root / ".env") == baseline["env_sha256"]
    source_changes = [
        d["id"]
        for d in store.rows("SELECT * FROM documents WHERE removed=0")
        if digest(Path(d["path"])) != d["sha256"]
    ]
    profile = expansion_settings(s)
    graph = nx.read_graphml(
        s.data_dir / "indexes" / profile.index_id / profile.index_id / "graph_chunk_entity_relation.graphml"
    )
    state = service.listing()
    local = {"kind": "HTTP transport checks, not browser click validation"}
    with httpx.Client(base_url="http://127.0.0.1:8765", timeout=30) as client:
        for endpoint in [
            "/",
            "/api/stage6/questions",
            "/api/stage6/scope",
            "/api/stage6/versions",
            "/api/stage6/export/all",
            "/api/answer-review/runs",
            "/api/answer-review/sessions",
        ]:
            response = client.get(endpoint)
            response.raise_for_status()
            local[endpoint] = {"status": response.status_code, "mime": response.headers.get("content-type")}
        scope = client.get("/api/stage6/scope").json()
        previews = []
        for e in scope:
            response = client.get(e["image_url"])
            response.raise_for_status()
            image = pymupdf.Pixmap(response.content)
            previews.append(
                {
                    "document_id": e["document_id"],
                    "physical_page": e["page"],
                    "width": image.width,
                    "height": image.height,
                    "sha256": hashlib.sha256(response.content).hexdigest(),
                }
            )
        local["source_previews"] = previews
        for endpoint in ["/api/graph?limit=300", "/api/expanded/graph?limit=300"]:
            response = client.get(endpoint)
            response.raise_for_status()
            g = response.json()
            local[endpoint] = {"nodes": len(g["nodes"]), "edges": len(g["edges"])}
    report = {
        "verified_at": now(),
        "index_id": profile.index_id,
        "graph": {"entities": graph.number_of_nodes(), "relations": graph.number_of_edges()},
        "review_progress": state["progress"],
        "material_hash": state["material_hash"],
        "configured_models": {"llm": profile.llm_spec, "embedding": profile.embedding_spec},
        "lightrag_version": version("lightrag-hku"),
        "code_sha256": {
            name: digest(s.root / name)
            for name in [
                "backend/review6.py",
                "research/stage6_experiments.py",
                "scripts/prepare_stage6.py",
                "frontend/src/GoldReview.tsx",
                "frontend/src/gold.css",
                "frontend/src/main.tsx",
                "backend/answer_review.py",
                "frontend/src/AnswerReview.tsx",
                "frontend/src/answer-review.css",
            ]
        },
        "recommended_categories": dict(
            collections.Counter(r["category"] for r in state["items"] if r["recommended"])
        ),
        "frozen_versions": service.versions(),
        "formal_experiment": {
            "status": "waiting_for_at_least_15_human_approved_answerable_questions",
            "calls_started": False,
        },
        "preservation": {
            "tracked_files": len(baseline["files"]),
            "modified_old_files": modified,
            "source_pdf_changes": source_changes,
            "env_unchanged": env_same,
            "ledgers_unchanged": ledgers == baseline["ledgers"],
            "ledger_counts": ledgers,
        },
        "http_checks": local,
        "browser_click_validation": {
            "status": "not_performed",
            "reason": "CUA: Local browser use is disabled in Work settings",
            "manual_checklist": "docs/STAGE6_REVIEW_GUIDE.md",
        },
    }
    grading = AnswerReview(s)
    with grading.connect() as db:
        session_kinds = {r["id"]: r["kind"] for r in db.execute("SELECT id,kind FROM sessions")}
        latest = {
            (r["session_id"], r["answer_id"]): json.loads(r["payload"])
            for r in db.execute("SELECT session_id,answer_id,payload FROM grades ORDER BY seq")
        }
    report["blind_review"] = {
        "runs": grading.runs(),
        "sessions_by_kind": dict(collections.Counter(session_kinds.values())),
        "submitted_by_kind": {
            kind: sum(
                row["status"] == "submitted" and session_kinds[sid] == kind
                for (sid, _), row in latest.items()
            )
            for kind in ["formal", "practice"]
        },
        "api_path": "/api/answer-review",
        "practice_is_formal_gold": False,
    }
    xml = service.directory / "offline-tests.xml"
    if xml.exists():
        suite = ET.parse(xml).getroot()[0]
        report["offline_tests"] = {
            k: suite.attrib[k] for k in ["tests", "failures", "errors", "skipped", "time"]
        }
    (service.directory / "status.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    assert not modified and not source_changes and env_same and ledgers == baseline["ledgers"], report[
        "preservation"
    ]
    print(json.dumps({k: v for k, v in report.items() if k != "http_checks"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
