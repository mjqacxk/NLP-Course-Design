"""Plot observed corpus statistics or real experiment files. Never synthesize missing values."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def export(fig, target, source, caption):
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target.with_suffix(".png"), dpi=240, facecolor="white")
    fig.savefig(target.with_suffix(".svg"), facecolor="white")
    plt.close(fig)
    target.with_suffix(".json").write_text(json.dumps({
        "source": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "caption": caption, "matplotlib": matplotlib.__version__,
        "transformations": "Counts or per-mode means of nonmissing observations; no imputation.",
        "audience": "NLP course research report; no journal-specific claim",
        "formats": ["PNG 240 dpi", "SVG"], "width_inches": 7.2,
        "uncertainty": "Corpus counts are a census; experiment means descriptive only, no inferential CI."}, ensure_ascii=False, indent=2), "utf-8")


def corpus(path, output):
    records = [r for r in json.loads(path.read_text("utf-8"))["files"] if r["status"] == "parsed"]
    labels = ["L" + re.search(r"lec(\d+)", r["name"], re.I)[1].zfill(2) for r in records]
    with plt.rc_context({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#253f63", "text.color": "#253f63", "svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
        bars = ax.bar(labels, [r["pages"] for r in records], color="#2865b7", width=.65)
        ax.bar_label(bars, padding=3, fontsize=9)
        ax.set(xlabel="Course lecture", ylabel="PDF pages", title="Pages in the imported NLP course materials")
        ax.set_ylim(0, max(r["pages"] for r in records) * 1.16)
        ax.yaxis.grid(True, alpha=.18)
        ax.set_axisbelow(True)
        export(fig, output / "corpus_pages", path, "12 source PDFs; 891 total pages. Each label maps to the lecture number in the material inventory.")
        fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
        bars = ax.bar(labels, [r["characters"] for r in records], color="#247c78", width=.65, hatch="//", edgecolor="white")
        ax.set(xlabel="Course lecture", ylabel="Extracted characters", title="Local OCR output by course lecture")
        ax.ticklabel_format(axis="y", style="plain")
        ax.set_ylim(bottom=0)
        ax.yaxis.grid(True, alpha=.18)
        ax.set_axisbelow(True)
        export(fig, output / "corpus_ocr_characters", path, "Character counts after local OCR, not OCR accuracy. Formulas, tables and graphics need visual verification.")


def experiments(run, output):
    summary = run / "summary.json"
    if not summary.exists() or not json.loads(summary.read_text("utf-8")):
        output.mkdir(parents=True, exist_ok=True)
        (output / "PENDING.md").write_text("No real experiment observations available. No performance chart generated.\n", "utf-8")
        return
    values = json.loads(summary.read_text("utf-8"))
    for key, title, unit in [("token_f1", "Lexical token F1 (not semantic accuracy)", "F1"),
                              ("recall_at_k", "Page-level retrieval recall", "Recall@K"),
                              ("elapsed_s", "Mean end-to-end query latency", "Seconds"),
                              ("input_tokens", "Mean reported input-token usage", "Tokens"),
                              ("output_tokens", "Mean reported output-token usage", "Tokens")]:
        observed = [(mode.upper(), row[key]) for mode, row in values.items() if row.get(key) is not None]
        if not observed:
            continue
        fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
        bars = ax.bar([r[0] for r in observed], [r[1] for r in observed], color="#2865b7")
        ax.bar_label(bars, fmt="%.3g", padding=4)
        ax.set(title=title, ylabel=unit, xlabel="Official retrieval mode", ylim=(0, max(r[1] for r in observed)*1.2 or 1))
        ax.spines[["top", "right"]].set_visible(False)
        export(fig, output / key, summary, title + ". Missing modes omitted explicitly; see summary.json sample counts and raw.jsonl.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", type=Path)
    p.add_argument("--run", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.corpus:
        corpus(args.corpus, args.output)
    if args.run:
        experiments(args.run, args.output)

