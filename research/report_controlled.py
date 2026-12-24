"""Export actual raw tasks and human-only scores. Figures require observed graded answers."""

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.answer_review import read_formal_run, resource_summary
from backend.parsing import digest
from backend.quality import fingerprint
from research.controlled_experiments import task_summary, write
from research.import_judgments import merge
from research.paired_analysis import paired_analysis


def report(run, output, labels_path=None, figures=False, *, root=ROOT):
    run = run.resolve()
    campaign, _, rows, _, _, _ = read_formal_run(root.resolve(), run)
    if campaign.get("phase") != "rectification":
        raise ValueError("此报告入口接收受控对比实验清单")
    for row in rows:
        row["rubric_score"] = None
    labels = (
        [json.loads(line) for line in labels_path.read_text("utf-8").splitlines() if line.strip()]
        if labels_path
        else []
    )
    if any(
        r.get("evaluation_kind") != "formal" or r.get("dataset_version") != campaign["dataset_version"]
        for r in labels
    ):
        raise ValueError("正式报告只接纳同一冻结题集的正式人工标签，练习不能导入")
    scored = merge(rows, labels)
    for row in scored:
        label = row.get("human_judgment")
        if label:
            if row["status"] != "success" or not row.get("answer", "").strip():
                raise ValueError("只有成功且含答案的任务可导入人工评分")
            row.update(
                {
                    k: label.get(k)
                    for k in [
                        "rubric_score",
                        "content_type",
                        "evidence_types",
                        "split",
                        "unsupported_claim_rate",
                        "evidence_sufficiency",
                        "refusal_correct",
                    ]
                }
            )
    output.mkdir(parents=True, exist_ok=True)
    source = {
        "manifest_sha256": digest(run / "manifest.json"),
        "task_sha256": {p.name: digest(p) for p in sorted((run / "tasks").glob("*.json"))},
        "human_labels_sha256": digest(labels_path) if labels_path else None,
        "dataset_version": campaign["dataset_version"],
        "protocol": campaign["protocol"],
    }
    source["report_version"] = fingerprint(source)
    write(output / "provenance.json", source)
    summary = {
        "methods": campaign["methods"],
        "reliability": task_summary(scored),
        "resources": resource_summary(scored),
        "paired": paired_analysis(scored),
        "by_content_type": {
            kind: paired_analysis([r for r in scored if r.get("content_type") == kind])
            for kind in sorted({r["content_type"] for r in scored if r.get("content_type")})
        },
        "dataset_kind": campaign["dataset_kind"],
        "human_labels": len(labels),
        "quality_status": "human_scored" if labels else "pending_human_review",
    }
    write(output / "summary.json", summary)
    with (output / "observations.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = [
            "question_id",
            "mode",
            "repeat",
            "status",
            "rubric_score",
            "human_accuracy",
            "faithfulness",
            "citation_accuracy",
            "unsupported_claim_rate",
            "evidence_sufficiency",
            "recall_at_k",
            "precision_at_k",
            "returned_precision_at_k",
            "evidence_recall",
            "necessary_evidence_coverage",
            "multi_hop_evidence_coverage",
            "input_tokens",
            "output_tokens",
            "api_calls",
            "elapsed_s",
            "estimated_cost_by_currency",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(scored)
    write(
        output / "errors.json",
        [
            {
                "question_id": r["question_id"],
                "mode": r["mode"],
                "status": r["status"],
                "error": r.get("message"),
                "human_error_tags": (r.get("human_judgment") or {}).get("error_tags", []),
                "notes": (r.get("human_judgment") or {}).get("notes"),
            }
            for r in scored
            if r["status"] != "success" or (r.get("human_judgment") or {}).get("error_tags")
        ],
    )
    if figures:
        if not labels:
            raise ValueError("没有真实人工评分，不绘制答案质量图")
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        values = summary["paired"]["descriptives"]
        fig, ax = plt.subplots(figsize=(9, 4.8))
        names = sorted(values)
        bars = ax.bar(names, [values[n]["mean"] for n in names], color="#316da8")
        for bar, name in zip(bars, names):
            interval = values[name]["ci95"]
            if interval:
                mean = values[name]["mean"]
                ax.errorbar(
                    bar.get_x() + bar.get_width() / 2,
                    mean,
                    yerr=[[max(0, mean - interval[0])], [max(0, interval[1] - mean)]],
                    color="#142e4c",
                    capsize=4,
                )
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.015,
                f"n={values[name]['question_n']}",
                ha="center",
                fontsize=8,
            )
        ax.set_ylim(0, 1.12)
        ax.set_ylabel("Mean rubric score (0–1)")
        ax.set_title(
            "Exploratory human scores / 95% question-bootstrap intervals\nFailures and missing scores reported separately; n<2 has no interval"
        )
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        for extension in ["png", "svg"]:
            fig.savefig(output / ("answer_scores." + extension), dpi=180)
        plt.close(fig)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args()
    report(args.run, args.output, args.labels, args.figures)
