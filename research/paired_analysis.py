"""Question-cluster paired analysis and ordinal inter-rater agreement; never invent labels."""

from collections import defaultdict, Counter
import math

import numpy as np


def paired_analysis(rows, reference="hybrid_text", seed=20261104, draws=10000):
    groups = defaultdict(list)
    for row in rows:
        value = row.get("rubric_score")
        if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            groups[(row["question_id"], row["mode"])].append(float(value))
    means = {key: sum(values) / len(values) for key, values in groups.items()}
    modes = sorted({m for _, m in means})
    comparisons = {}
    for mode in modes:
        if mode == reference:
            continue
        ids = sorted(q for q, m in means if m == reference and (q, mode) in means)
        differences = [means[(q, mode)] - means[(q, reference)] for q in ids]
        if not differences:
            comparisons[mode] = {"paired_n": 0, "mean_difference": None, "ci95": None}
            continue
        values = np.asarray(differences)
        bootstrap = (
            np.random.default_rng(seed).choice(values, size=(draws, len(values)), replace=True).mean(axis=1)
        )
        comparisons[mode] = {
            "paired_n": len(ids),
            "mean_difference": float(values.mean()),
            "median_difference": float(np.median(values)),
            "sample_std_difference": float(values.std(ddof=1)) if len(values) > 1 else None,
            "ci95": [float(x) for x in np.quantile(bootstrap, [0.025, 0.975])] if len(values) >= 2 else None,
            "wins": int((values > 1e-12).sum()),
            "ties": int((abs(values) <= 1e-12).sum()),
            "losses": int((values < -1e-12).sum()),
            "per_question": [{"question_id": q, "difference": d} for q, d in zip(ids, differences)],
        }
    descriptives = {}
    for mode in modes:
        values = np.asarray([v for (q, m), v in means.items() if m == mode])
        descriptives[mode] = {
            "question_n": len(values),
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "sample_std": float(values.std(ddof=1)) if len(values) > 1 else None,
            "ci95": [
                float(x)
                for x in np.quantile(
                    np.random.default_rng(seed)
                    .choice(values, size=(draws, len(values)), replace=True)
                    .mean(axis=1),
                    [0.025, 0.975],
                )
            ]
            if len(values) >= 2
            else None,
        }
    return {
        "reference": reference,
        "descriptives": descriptives,
        "comparisons": comparisons,
        "bootstrap": {
            "unit": "question; repeats averaged within question",
            "draws": draws,
            "seed": seed,
            "method": "percentile",
        },
        "interpretation": "exploratory; missing scores excluded pairwise with paired_n; no significance test or universal advantage asserted",
    }


def agreement(first, second):
    """Linear-weighted Cohen kappa for common point grades; disagreements remain explicit."""
    grade = {"incorrect": 0, "partial": 1, "correct": 2}

    def points(rows):
        return {
            (r["question_id"], r["mode"], r["repeat"], p): grade[g]
            for r in rows
            for p, g in r.get("point_scores", {}).items()
            if g in grade
        }

    a, b = points(first), points(second)
    keys = sorted(a.keys() & b.keys())
    if not keys:
        return {"n_points": 0, "weighted_kappa": None, "exact_agreement": None, "disagreements": []}
    observed = sum(abs(a[k] - b[k]) / 2 for k in keys) / len(keys)
    counts_a, counts_b = Counter(a[k] for k in keys), Counter(b[k] for k in keys)
    expected = (
        sum(counts_a[i] * counts_b[j] * abs(i - j) / 2 for i in range(3) for j in range(3)) / len(keys) ** 2
    )
    return {
        "n_points": len(keys),
        "weighted_kappa": 1 - observed / expected if expected else None,
        "exact_agreement": sum(a[k] == b[k] for k in keys) / len(keys),
        "weighting": "linear ordinal distance; no AI raters; descriptive correlated point labels",
        "disagreements": [
            {
                "question_id": k[0],
                "mode": k[1],
                "repeat": k[2],
                "point_id": k[3],
                "first": a[k],
                "second": b[k],
            }
            for k in keys
            if a[k] != b[k]
        ],
    }
