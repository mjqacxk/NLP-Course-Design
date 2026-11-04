"""Independent preservation, local-index/API checks, zero new model requests."""

import hashlib
import json
import sqlite3
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import httpx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import Settings
from backend.store import Store, now


def main():
    s = Settings()
    out = s.root / "research/stage5"
    baseline = json.loads((out / "baseline.json").read_text("utf-8"))
    changed = [
        name
        for name, sha in baseline["files"].items()
        if not (s.root / name).exists() or hashlib.sha256((s.root / name).read_bytes()).hexdigest() != sha
    ]
    ledgers = {}
    for filename, table, campaign in [
        ("llm_usage.sqlite", "requests", "campaign"),
        ("embedding_usage.sqlite", "attempts", "budget_id"),
    ]:
        with sqlite3.connect(s.data_dir / filename) as db:
            ledgers[filename] = dict(
                db.execute(f"SELECT {campaign},COUNT(*) FROM {table} GROUP BY {campaign}").fetchall()
            )
    store = Store(s.data_dir)
    docs = store.rows("SELECT * FROM documents WHERE removed=0")
    source_ok = all(hashlib.sha256(Path(d["path"]).read_bytes()).hexdigest() == d["sha256"] for d in docs)
    env_ok = hashlib.sha256((s.root / ".env").read_bytes()).hexdigest() == baseline["env_sha256"]
    vectors = []
    for path in (s.data_dir / "semantic_indexes").rglob("vectors.json"):
        value = json.loads(path.read_text("utf-8"))
        import base64

        matrix = value["matrix"]
        if isinstance(matrix, str):
            matrix = np.frombuffer(base64.b64decode(matrix), dtype=np.float32).reshape(
                len(value["data"]), value["embedding_dim"]
            )
        else:
            matrix = np.asarray(matrix)
        good = matrix.shape == (8, 1024) and np.isfinite(matrix).all()
        vectors.append(
            {
                "path": str(path),
                "shape": list(matrix.shape),
                "finite": bool(good),
                "verification": "local saved-vector reload only; no new semantic-query API call",
            }
        )
    checks = {}
    gold_count=0
    for route in [
        "/",
        "/api/health",
        "/api/stage5/graph",
        "/api/stage5/questions",
        "/api/stage5/experiments",
        "/api/stage5/errors",
        "/api/stage5/figures/efficiency.png",
        "/api/expanded/graph?limit=300",
        "/api/graph?limit=300",
        "/api/models/status",
    ]:
        response = httpx.get("http://127.0.0.1:8765" + route, timeout=30)
        checks[route] = {
            "status": response.status_code,
            "cache_control": response.headers.get("cache-control"),
            "bytes": len(response.content),
        }
        if route=='/api/stage5/questions':
            gold_count=sum(r['review_status']=='approved' and r.get('reviewer_kind')=='human' and r['question_type']!='unanswerable' for r in response.json()['sets']['current40'])
        if route.startswith("/api/expanded/graph") or route.startswith("/api/graph?"):
            value = response.json()
            checks[route].update(
                nodes=len(value["nodes"]),
                edges=len(value["edges"]),
                traceable_edges=sum(bool(e.get("sources")) for e in value["edges"]),
            )
    tests = {}
    path = out / "offline-tests.xml"
    if path.exists():
        suites = ET.parse(path).getroot().findall("testsuite")
        tests = {k: sum(int(t.get(k, 0)) for t in suites) for k in ["tests", "failures", "errors", "skipped"]}
        tests["passed"] = tests["tests"] - tests["failures"] - tests["errors"] - tests["skipped"]
    result = {
        "checked_at": now(),
        "preserved_files": len(baseline["files"]),
        "changed_files": changed,
        "source_pdf_hashes_match": source_ok,
        "env_unchanged": env_ok,
        "keys_present_distinct": bool(s.llm_key and s.embed_key and s.llm_key != s.embed_key),
        "ledgers": ledgers,
        "old_ledgers_unchanged": ledgers == baseline["ledgers"],
        "new_model_calls": 0 if ledgers == baseline["ledgers"] else None,
        "semantic_indexes": vectors,
        "http": checks,
        "tests": tests,
        "browser_final_ui_acceptance": "pending: local browser tools still report disabled after user enablement reply",
        "formal_human_gold": gold_count,
        "formal_quality_scores": None,
    }
    (out / "verification.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    assert not changed and source_ok and env_ok and result["old_ledgers_unchanged"]
    assert all(v["status"] == 200 for v in checks.values()) and all(v["finite"] for v in vectors)
    assert (
        checks["/api/expanded/graph?limit=300"]["nodes"] == 239
        and checks["/api/expanded/graph?limit=300"]["edges"] == 254
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
