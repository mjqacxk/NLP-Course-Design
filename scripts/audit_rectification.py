"""Read-only local audit. Writes only the new rectification status; no provider clients."""

import collections
import hashlib
import importlib.metadata
import json
import sqlite3
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import httpx
import lightrag
import networkx as nx

from backend.config import Settings
from backend.expansion import expansion_settings
from backend.parsing import digest
from backend.review6 import ReviewService
from backend.stage5 import review_metrics
from backend.store import Store, now
from backend.text_baseline import TextBaseline
from backend.quality import ReviewDB


def main():
    s = Settings()
    directory = s.root / "research/rectification"
    baseline = json.loads((directory / "baseline.json").read_text("utf-8"))
    changed = [
        name
        for name, sha in baseline["protected_files"].items()
        if not (s.root / name).is_file() or digest(s.root / name) != sha
    ]
    ledger_counts, ledger_totals = {}, {}
    for file, table, column in [
        ("llm_usage.sqlite", "requests", "campaign"),
        ("embedding_usage.sqlite", "attempts", "budget_id"),
    ]:
        with sqlite3.connect(f"file:{(s.data_dir / file).as_posix()}?mode=ro", uri=True) as db:
            ledger_counts[file] = dict(db.execute(f"SELECT {column},COUNT(*) FROM {table} GROUP BY {column}"))
            if file == "llm_usage.sqlite":
                for campaign, count in ledger_counts[file].items():
                    events = [
                        json.loads(r[0])
                        for r in db.execute(
                            "SELECT event FROM requests WHERE campaign=? AND event IS NOT NULL", (campaign,)
                        )
                    ]
                    ledger_totals[campaign] = {
                        "requests": count,
                        **{
                            key: sum(e.get(key) or 0 for e in events)
                            for key in ["input_tokens", "output_tokens", "estimated_cost"]
                        },
                    }
    store = Store(s.data_dir)
    documents = store.rows("SELECT * FROM documents WHERE removed=0")
    pages = store.rows("SELECT * FROM pages ORDER BY document_id,page")
    source_changes = [d["id"] for d in documents if digest(Path(d["path"])) != d["sha256"]]
    profile = expansion_settings(s)
    graph_path = (
        s.data_dir / "indexes" / profile.index_id / profile.index_id / "graph_chunk_entity_relation.graphml"
    )
    graph = nx.read_graphml(graph_path)
    index_sources = store.rows("SELECT * FROM chunk_sources WHERE index_id=?", (profile.index_id,))
    mapped = {r["chunk_id"] for r in index_sources}
    untraceable = sum(
        not row.get("source_id") or not set(row["source_id"].split("<SEP>")) <= mapped
        for row in [*dict(graph.nodes(data=True)).values(), *[v for _, _, v in graph.edges(data=True)]]
    )
    review = ReviewService(s, store)
    state = review.listing()
    audit = json.loads((directory / "question_audit.json").read_text("utf-8"))
    material = json.loads((s.root / "research/stage5/graph_audit.json").read_text("utf-8"))
    graph_reviews = ReviewDB(s.data_dir / "stage5_review.sqlite").reviews(material["snapshot"])
    text = TextBaseline.build(profile, store)
    versions = json.loads((s.root / "research/versions.json").read_text("utf-8"))
    installed = Path(lightrag.__file__).parent
    source_match = {
        name: hashlib.sha256((installed / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        == expected["sha256_lf"]
        for name, expected in versions["files"].items()
    }
    xml = ET.parse(directory / "offline-tests.xml").getroot()[0]
    local_http = {}
    with httpx.Client(base_url="http://127.0.0.1:8765", timeout=30) as client:
        for endpoint in [
            "/",
            "/api/stage6/questions",
            "/api/stage6/versions",
            "/api/answer-review/runs",
            "/api/research-evidence/pages",
            "/api/stage5/graph",
            "/api/expanded/graph?limit=300",
        ]:
            response = client.get(endpoint)
            response.raise_for_status()
            local_http[endpoint] = {
                "status": response.status_code,
                "mime": response.headers.get("content-type"),
            }
    with sqlite3.connect(s.data_dir / "answer_review.sqlite") as db:
        blind = {
            table: db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ["sessions", "grades", "adjudications"]
        }
    with sqlite3.connect(s.data_dir / "research_evidence.sqlite") as db:
        corrections = db.execute("SELECT COUNT(*) FROM corrections").fetchone()[0]
    report = {
        "verified_at": now(),
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "baseline_commit": "0835bc6",
        "preservation": {
            "protected_files": len(baseline["protected_files"]),
            "changed_files": changed,
            "changed_sources": source_changes,
            "env_unchanged": digest(s.root / ".env") == baseline["env_sha256"],
            "ledger_counts_unchanged": ledger_counts == baseline["ledger_counts"],
        },
        "source_data": {
            "documents": len(documents),
            "physical_pages": sum(d["page_count"] for d in documents),
            "parsed_pages": len(pages),
            "nonempty_pages": sum(bool(p["text"].strip()) for p in pages),
            "characters": sum(len(p["text"]) for p in pages),
        },
        "ocr": {
            "formula_flagged_pages": sum(
                bool(json.loads(p["metadata"]).get("formula_markers")) for p in pages
            ),
            "needs_review_pages": sum(bool(json.loads(p["metadata"]).get("needs_review")) for p in pages),
            "human_corrections": corrections,
            "CER": None,
            "WER": None,
        },
        "graph": {
            "index_id": profile.index_id,
            "sha256": digest(graph_path),
            "chunks": len(mapped),
            "entities": len(graph),
            "relations": graph.number_of_edges(),
            "isolated": list(nx.isolates(graph)),
            "untraceable_items": untraceable,
            "semantic_reviews": len(graph_reviews),
            "samples": dict(
                collections.Counter(r["kind"] + ":" + r["sampling"] for r in material["samples"])
            ),
            "risk_counts": material["risk_counts"],
            "human_quality": review_metrics(material["items"], graph_reviews, material["samples"]),
        },
        "text_baseline": text.manifest,
        "question_audit": {
            "full_pool": len(audit["full100"]),
            "full_pool_missing_answers": sum(
                any("缺参考答案" in f for f in r["findings"]) for r in audit["full100"].values()
            ),
            "current": len(state["items"]),
            "recommended": sum(r["recommended"] for r in state["items"]),
            "content_types": dict(collections.Counter(r["research"]["content_type"] for r in state["items"])),
            "strict_multihop_confirmed": sum(
                "multi_hop" in r["research"]["evidence_types"] and r["research"]["human_necessity_confirmed"]
                for r in state["items"]
            ),
            "progress": state["progress"],
            "frozen": review.versions(),
        },
        "blind_review": blind,
        "formal_runs": len(list((directory / "runs").glob("*/manifest.json"))),
        "models": {"llm": profile.llm_spec, "embedding": profile.embedding_spec},
        "lightrag": {
            "version": importlib.metadata.version("lightrag-hku"),
            "official_tag_commit": versions["engineering_commit"],
            "installed_source_matches": source_match,
        },
        "dependency_locks": {
            name: digest(s.root / name) for name in ["requirements.lock.txt", "frontend/package-lock.json"]
        },
        "historical_usage": {"counts": ledger_counts, "llm_totals": ledger_totals},
        "new_model_calls": 0 if ledger_counts == baseline["ledger_counts"] else None,
        "offline_tests": dict(xml.attrib),
        "local_http": {
            "kind": "HTTP transport checks, separate from recorded real browser acceptance",
            "checks": local_http,
        },
        "browser_acceptance": "research/rectification/browser_acceptance.json",
    }
    (directory / "status.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    assert (
        not changed
        and not source_changes
        and report["preservation"]["env_unchanged"]
        and report["preservation"]["ledger_counts_unchanged"]
    ), report["preservation"]
    assert all(source_match.values()), source_match
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "preservation",
                    "source_data",
                    "ocr",
                    "blind_review",
                    "formal_runs",
                    "new_model_calls",
                    "offline_tests",
                ]
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
