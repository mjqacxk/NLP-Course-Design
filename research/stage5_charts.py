"""Replay observations into figures/tables. No clients or simulated research scores."""

import csv
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def render(rows, output, title, source):
    output.mkdir(parents=True, exist_ok=True)
    fields = [
        "question",
        "mode",
        "elapsed_s",
        "input_tokens",
        "output_tokens",
        "llm_requests",
        "embedding_requests",
        "estimated_usd",
    ]
    with (output / "observations.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in fields})
    modes = ["naive", "local", "global", "hybrid", "mix"]
    with plt.rc_context({"font.size": 10, "svg.fonttype": "none", "figure.facecolor": "white"}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
        table = []
        for position, mode in enumerate(modes):
            values = [r for r in rows if r["mode"] == mode and r.get("elapsed_s") is not None]
            if not values:
                continue
            delays = [r["elapsed_s"] for r in values]
            axes[0].scatter(
                [position] * len(delays),
                delays,
                marker="o",
                color="#0072B2",
                alpha=0.8,
                label="Individual query" if position == 0 else None,
            )
            axes[0].scatter(
                position,
                statistics.mean(delays),
                marker="_",
                s=250,
                color="black",
                label="Mean" if position == 0 else None,
            )
            costs = [r["estimated_usd"] for r in values if r.get("estimated_usd") is not None]
            if len(costs) == len(values):
                axes[1].bar(
                    position, sum(costs), color="#0072B2", hatch="//", edgecolor="black", linewidth=0.5
                )
            table.append(
                {
                    "mode": mode,
                    "n": len(values),
                    "mean_latency_s": statistics.mean(delays),
                    "total_estimated_usd": sum(costs) if len(costs) == len(values) else None,
                    "answer_accuracy": None,
                    "faithfulness": None,
                    "citation_accuracy": None,
                }
            )
        axes[0].set(ylabel="Latency (seconds)", ylim=(0, None))
        axes[0].legend(fontsize=8)
        axes[1].set(ylabel="Total estimated API cost (USD)", ylim=(0, None))
        for ax in axes:
            ax.set_xticks(range(5), [m.upper() for m in modes])
            ax.grid(axis="y", alpha=0.2)
            ax.set_axisbelow(True)
        fig.suptitle(title, fontsize=12)
        fig.savefig(output / "efficiency.png", dpi=180)
        fig.savefig(output / "efficiency.svg")
        plt.close(fig)
    manifest = {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "title": title,
        "new_model_calls": 0,
        "destination": "provisional internal B-track research materials; publisher specification pending",
        "transformations": [
            f"all{len(rows)} saved successful query observations, no quality filtering",
            "mean latency and sum of per-query costs",
            "no confidence intervals; independent unit is question, repeats do not create new questions",
        ],
        "missing_data": "human quality scores are null; no zero-valued score bars",
        "alt_text": "Individual latency dots and mean marks with total estimated API costs. Historical five-page diagnostics, not forty-page efficacy evidence.",
        "outputs": ["observations.csv", "efficiency.png", "efficiency.svg"],
        "table": table,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), "utf-8")
    return manifest


def main():
    source = ROOT / "research/deepseek/runs/6e273870910702a5/retrieval.json"
    rows = []
    for original in json.loads(source.read_text("utf-8"))["results"]:
        usage = original["usage"]
        rows.append(
            {
                "question": original["question"],
                "mode": original["mode"],
                "elapsed_s": original["elapsed_s"],
                **{
                    k: usage[k]
                    for k in ["input_tokens", "output_tokens", "llm_requests", "embedding_requests"]
                },
                "estimated_usd": usage["estimated_cost_by_currency"]["USD"],
            }
        )
    report = render(
        rows,
        ROOT / "research/stage5/figures",
        "Historical 5-page diagnostics (n=5/mode); quality unscored",
        source,
    )
    runs = []
    for manifest in (ROOT / "research/stage5/runs").glob("*/manifest.json"):
        config = json.loads(manifest.read_text("utf-8"))
        raw = manifest.parent / "raw.jsonl"
        if raw.exists() and config.get("run_type") in ["formal", "diagnostic"]:
            runs.append(
                {
                    "id": manifest.parent.name,
                    "manifest": config,
                    "rows": [
                        json.loads(line) for line in raw.read_text("utf-8").splitlines() if line.strip()
                    ],
                }
            )
    (ROOT / "research/stage5/experiment_dashboard.json").write_text(
        json.dumps(
            {
                "historical": {
                    "run_type": "historical_real_diagnostic",
                    "scope_pages": 5,
                    "table": report["table"],
                    "rows": rows,
                    "source": str(source),
                    "chart_url": "/api/stage5/figures/efficiency.png",
                },
                "runs": runs,
                "formal_scores": None,
            },
            ensure_ascii=False,
            indent=2,
        ),
        "utf-8",
    )
    print("Replayed25 real historical observations; no new calls; formal scores remain null")


if __name__ == "__main__":
    main()
