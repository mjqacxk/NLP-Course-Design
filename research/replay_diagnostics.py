"""Replay already-paid real traces; this command never instantiates a model client."""

import json
import statistics
from pathlib import Path
from backend.quality import fingerprint


def replay(source, target):
    artifact = json.loads(source.read_text("utf-8"))
    modes = {}
    for mode in ("naive", "local", "global", "hybrid", "mix"):
        rows = [r for r in artifact["results"] if r["mode"] == mode]
        delays = sorted(r["elapsed_s"] for r in rows)
        p = (len(delays) - 1) * 0.95
        a = int(p)
        modes[mode] = {
            "n": len(rows),
            "mean_latency_s": statistics.mean(delays),
            "p95_latency_s": delays[a] + (delays[min(a + 1, len(delays) - 1)] - delays[a]) * (p - a),
            "llm_requests": sum(r["usage"]["llm_requests"] for r in rows),
            "embedding_requests": sum(r["usage"]["embedding_requests"] for r in rows),
            "input_tokens": sum(r["usage"]["input_tokens"] for r in rows),
            "output_tokens": sum(r["usage"]["output_tokens"] for r in rows),
            "estimated_cost_by_currency": {
                c: sum(r["usage"]["estimated_cost_by_currency"].get(c, 0) for r in rows)
                for c in ("USD", "CNY")
            },
            "answer_accuracy": None,
            "faithfulness": None,
            "recall_at_k": None,
            "mrr_at_k": None,
            "ndcg_at_k": None,
            "interpretation": "5-question functional diagnostics; no human gold, no comparative efficacy claim",
        }
    result = {
        "run_type": "replay_of_real_diagnostics",
        "source": str(source),
        "source_fingerprint": fingerprint(artifact),
        "new_model_calls": 0,
        "modes": modes,
        "offline_build_cost_reference": "research/stage4/audit.json#ledgers/build_only",
    }
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    return result


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    replay(
        root / "research/deepseek/runs/6e273870910702a5/retrieval.json",
        root / "research/stage4/diagnostic_comparison.json",
    )
