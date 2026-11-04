"""Offline, same-size comparison, respecting gaps in sparse physical-page selections."""

import json
import copy
import sys
from pathlib import Path
import statistics
import re

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import tiktoken
from backend.chunking import make_chunks
from backend.config import Settings
from backend.expansion import expansion_settings
from backend.store import Store
from backend.quality import fingerprint


def compare(s, store):
    encoder = tiktoken.get_encoding("cl100k_base")
    output = {}
    scope = s.kg_scope["pages"]
    for strategy in ["fixed", "structure"]:
        profile = copy.copy(s)
        profile.strategy = strategy
        chunks = []
        for doc in sorted({p["document_id"] for p in scope}):
            allowed = {p["page"] for p in scope if p["document_id"] == doc}
            runs = []
            for page in [p for p in store.pages(doc) if p["page"] in allowed]:
                if not runs or runs[-1][-1]["page"] + 1 != page["page"]:
                    runs.append([])
                runs[-1].append(page)
            for run in runs:
                chunks += make_chunks(doc, run, profile)
        lengths = [len(encoder.encode(c["text"], disallowed_special=())) for c in chunks]
        overlap_tokens = 0
        for previous, current in zip(chunks, chunks[1:]):
            if (
                previous["document_id"] == current["document_id"]
                and previous["page_end"] >= current["page_start"]
            ):
                a = encoder.encode(
                    re.sub(r"^\[SOURCE[^\]]*\]\n", "", previous["text"]), disallowed_special=()
                )
                b = encoder.encode(re.sub(r"^\[SOURCE[^\]]*\]\n", "", current["text"]), disallowed_special=())
                overlap_tokens += next(
                    (n for n in range(min(s.overlap, len(a), len(b)), 0, -1) if a[-n:] == b[:n]), 0
                )
        output[strategy] = {
            "chunks": len(chunks),
            "size": s.chunk_tokens,
            "overlap_setting": s.overlap,
            "mean_tokens_including_source": statistics.mean(lengths),
            "min_tokens": min(lengths),
            "max_tokens": max(lengths),
            "token_lengths": lengths,
            "observed_overlap_tokens": overlap_tokens,
            "token_excess_including_headers": sum(lengths)
            - sum(
                len(encoder.encode(p["text"], disallowed_special=()))
                for d in {x["document_id"] for x in scope}
                for p in store.pages(d)
                if (d, p["page"]) in {(q["document_id"], q["page"]) for q in scope}
            ),
            "semantic_knowledge_breaks": None,
            "note": "Length excess includes SOURCE headers; semantic breaks need human labels. Gaps never become fake source ranges.",
            "chunk_text_sha256": [fingerprint(c) for c in chunks],
        }
    return {
        "index_id": s.index_id,
        "scope": scope,
        "comparison": output,
        "new_model_calls": 0,
        "new_graph_built": False,
    }


if __name__ == "__main__":
    base = Settings()
    result = compare(expansion_settings(base), Store(base.data_dir))
    path = base.root / "research/rectification/chunk_comparison.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    print(
        json.dumps(
            {
                k: {
                    name: data
                    for name, data in v.items()
                    if name not in {"token_lengths", "chunk_text_sha256"}
                }
                for k, v in result["comparison"].items()
            },
            ensure_ascii=False,
        )
    )
