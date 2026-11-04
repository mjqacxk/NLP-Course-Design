"""Local preservation and zero-new-call audit. No HTTP or model inference."""

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT, Settings
from backend.llm import DeepSeekClient
from backend.semantic import SemanticService
from backend.store import Store, now


def audit():
    s = Settings()
    store = Store(s.data_dir)
    baseline = json.loads((ROOT / "research/deepseek/baseline.json").read_text("utf-8"))
    docs = store.rows("SELECT id,path,sha256 FROM documents WHERE removed=0")
    ocr = store.rows(
        "SELECT count(*) total,sum(length(text)) chars,sum(CASE WHEN trim(text)!='' THEN 1 ELSE 0 END) nonempty FROM pages"
    )[0]
    current = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (s.data_dir / "semantic_indexes").rglob("*")
        if p.is_file()
    }
    with sqlite3.connect(s.data_dir / "embedding_usage.sqlite") as db:
        old_used = db.execute(
            "SELECT count(*) FROM attempts WHERE budget_id=?", (baseline["embedding_budget_id"],)
        ).fetchone()[0]
        new_used = db.execute(
            "SELECT count(*) FROM attempts WHERE budget_id=?", (s.kg_embedding_budget_id,)
        ).fetchone()[0]
    client = DeepSeekClient(s)
    public_files = []
    suffixes = {
        ".py",
        ".ts",
        ".tsx",
        ".js",
        ".html",
        ".css",
        ".md",
        ".json",
        ".jsonl",
        ".log",
        ".xml",
        ".toml",
        ".txt",
    }
    for directory in (
        "backend",
        "frontend/src",
        "frontend/dist",
        "tests",
        "scripts",
        "docs",
        "research/deepseek",
    ):
        public_files.extend(
            p for p in (ROOT / directory).rglob("*") if p.is_file() and p.suffix.lower() in suffixes
        )
    telemetry = s.data_dir / "telemetry.jsonl"
    public_files.extend([ROOT / "README.md", ROOT / ".env.example", ROOT / "pyproject.toml"])
    if telemetry.exists():
        public_files.append(telemetry)
    secrets = [key.encode() for key in (s.llm_key, s.embed_key) if key]
    matches = [
        str(p.relative_to(ROOT)) for p in public_files if any(key in p.read_bytes() for key in secrets)
    ]
    return {
        "checked_at": now(),
        "documents": len(docs),
        "source_hashes_match": sum(
            Path(d["path"]).is_file()
            and hashlib.sha256(Path(d["path"]).read_bytes()).hexdigest() == d["sha256"]
            for d in docs
        ),
        "ocr": ocr,
        "ocr_counts_unchanged": ocr == baseline["ocr"],
        "semantic_files_unchanged": current == baseline["semantic_files"],
        "semantic_index": SemanticService(s, store).status()["index"],
        "previous_embedding_attempts": old_used,
        "previous_embedding_attempts_unchanged": old_used == baseline["embedding_attempts"],
        "stage3_embedding_attempts": new_used,
        "stage3_llm_attempts": client.ledger.status()["requests"],
        "llm_key_present": bool(s.llm_key),
        "llm_calls_enabled": s.enabled,
        "kg_embedding_calls_enabled": s.kg_embedding_enabled,
        "production_graph_index_rows": store.rows("SELECT count(*) n FROM index_documents")[0]["n"],
        "credential_scan_files": len(public_files),
        "credential_exposure_matches": matches,
    }


if __name__ == "__main__":
    result = audit()
    (ROOT / "research/deepseek/preservation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), "utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
