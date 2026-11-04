"""Read-only source audit and review materials; never initializes model clients."""

import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import Settings
from backend.stage5 import graph_audit, dataset_materials
from backend.store import Store, now


def main():
    s = Settings()
    store = Store(s.data_dir)
    out = s.root / "research/stage5"
    out.mkdir(exist_ok=True)
    graph = graph_audit(s, store)
    datasets = dataset_materials(s, store)
    for name, value in [("graph_audit.json", graph), ("datasets.json", datasets)]:
        (out / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf-8")
    for set_id, rows in datasets.items():
        (out / (set_id + "_candidates.jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8"
        )
    summary = {
        "checked_at": now(),
        "snapshot": graph["snapshot"],
        "entities": sum(i["kind"] == "entity" for i in graph["items"]),
        "relations": sum(i["kind"] == "relation" for i in graph["items"]),
        "risk_counts": graph["risk_counts"],
        "isolated": graph["isolated"],
        "duplicates": graph["exact_duplicate_candidates"],
        "synonyms": graph["synonym_candidates"],
        "samples": dict(collections.Counter(s["kind"] + ":" + s["sampling"] for s in graph["samples"])),
        "dataset_counts": {k: len(v) for k, v in datasets.items()},
        "human_gold": 0,
        "scope_warning": "All candidate matches are automatic. Formal availability comes from server-side human approvals.",
        "graph_quality_scores": None,
        "new_model_calls": 0,
    }
    (out / "audit_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
