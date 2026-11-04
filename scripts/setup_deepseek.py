"""Prepare non-secret defaults without enabling or authorizing any model calls."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT, Settings
from backend.pilot import make_plan
from backend.store import Store

DEFAULTS = {
    "LLM_PROVIDER": "DeepSeek",
    "LLM_BASE_URL": "https://api.deepseek.com",
    "LLM_MODEL": "deepseek-flash",
    "LLM_MODE": "real",
    "LLM_THINKING": "disabled",
    "LLM_MODEL_REVISION": "DeepSeek-V4.1-Flash-1017",
    "LLM_MAX_INPUT_TOKENS": "32768",
    "LLM_MAX_OUTPUT_TOKENS": "4096",
    "LLM_TIMEOUT_SECONDS": "120",
    "LLM_MAX_RETRIES": "1",
    "LLM_MIN_INTERVAL_SECONDS": "1",
    "MAX_MODEL_CALLS": "80",
    "LLM_BUDGET_ID": "deepseek-kg-pilot-v1",
    "LLM_TOTAL_INPUT_TOKENS": "600000",
    "LLM_TOTAL_OUTPUT_TOKENS": "200000",
    "LLM_MAX_COST_USD": "0.50",
    "LLM_INPUT_PRICE": "0.30",
    "LLM_OUTPUT_PRICE": "1.20",
    "LLM_CACHE_HIT_PRICE": "0.006",
    "KG_EMBEDDING_CALLS_ENABLED": "false",
    "KG_EMBEDDING_BUDGET_ID": "deepseek-kg-bge-pilot-v1",
    "KG_EMBEDDING_MAX_CALLS": "100",
    "KG_EMBEDDING_TOTAL_TOKENS": "150000",
}


def configure():
    path = ROOT / ".env"
    lines = path.read_text("utf-8").splitlines() if path.exists() else []
    present = {
        line.partition("=")[0]: i
        for i, line in enumerate(lines)
        if "=" in line and not line.lstrip().startswith("#")
    }
    for key, value in DEFAULTS.items():
        if key in present:
            previous = lines[present[key]].partition("=")[2].strip()
            if not previous or key == "MAX_MODEL_CALLS" and previous == "0":
                lines[present[key]] = key + "=" + value
        else:
            lines.append(key + "=" + value)
    if "LLM_API_KEY" not in present:
        lines.append("LLM_API_KEY=")
    # Deliberately leave existing model switches untouched; defaults never turn calls on.
    if "MODEL_CALLS_ENABLED" not in present:
        lines.append("MODEL_CALLS_ENABLED=false")
    path.write_text("\n".join(lines) + "\n", "utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configure", action="store_true")
    args = parser.parse_args()
    if args.configure:
        configure()
    s = Settings()
    plan = make_plan(s, Store(s.data_dir))
    out = ROOT / "research/deepseek"
    out.mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), "utf-8")
    print(
        json.dumps(
            {
                "env_path": str(ROOT / ".env"),
                "llm_key_present": bool(s.llm_key),
                "llm_calls_enabled": s.enabled,
                "kg_embedding_calls_enabled": s.kg_embedding_enabled,
                "plan_hash": plan["plan_hash"],
                "pages": len(plan["scope"]["pages"]),
                "chunks": plan["chunk_count"],
                "model": s.llm_model,
                "llm_request_cap": s.max_calls,
                "llm_cost_cap_usd": s.llm_usd_cap,
                "calls_made": 0,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
