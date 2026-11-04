import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--allow-model-calls", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, str(root / "research/run_experiments.py"), "--dataset", str(args.dataset),
               "--output", str(args.output), "--repeats", str(args.repeats)]
    command += ["--allow-model-calls"] if args.allow_model_calls else ["--dry-run"]
    subprocess.run(command, cwd=root, check=True)
    if not args.allow_model_calls:
        return
    subprocess.run([sys.executable, str(root / "research/plot_results.py"), "--run", str(args.output),
                    "--output", str(args.output / "figures")], cwd=root, check=True)
    summary = json.loads((args.output / "summary.json").read_text("utf-8"))
    lines = ["# Experiment results", "", "Only successful recorded queries contribute to means. Null metrics remain missing.", "",
             "|Mode|Successful queries|Page Recall@K|Lexical F1|Mean latency (s)|P95 (s)|", "|---|---:|---:|---:|---:|---:|"]
    def fmt(value):
        return f"{value:.4f}" if value is not None else "not measured"
    for mode, row in summary.items():
        lines.append(f"|{mode}|{row['n_success']}|{fmt(row['recall_at_k'])}|{fmt(row['token_f1'])}|{fmt(row['elapsed_s'])}|{fmt(row['latency_p95_s'])}|")
    lines += ["", "Semantic accuracy, faithfulness, citation support and unsupported-answer judgments require independent human review. This report does not infer them from lexical overlap."]
    (args.output / "REPORT.md").write_text("\n".join(lines) + "\n", "utf-8")


if __name__ == "__main__":
    main()
