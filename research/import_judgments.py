"""Join human-only judgments to frozen answer hashes; raw model answers stay immutable."""

import argparse
import hashlib
import json
from pathlib import Path
from research.run_experiments import summarize

FIELDS = ("human_accuracy", "faithfulness", "answer_relevance", "citation_accuracy", "unsupported_answer")


def merge(raw, labels):
    keys = {(r["question_id"], r["mode"], r["repeat"]): r for r in raw}
    if len(keys) != len(raw):
        raise ValueError("原始样本键重复")
    seen = set()
    result = {key: dict(row) for key, row in keys.items()}
    for label in labels:
        key = (label["question_id"], label["mode"], label["repeat"])
        if key in seen or key not in keys:
            raise ValueError("裁决样本不存在或重复")
        seen.add(key)
        row = keys[key]
        if (
            not label.get("reviewer", "").strip()
            or not label.get("reviewed_at")
            or label.get("reviewer_kind") != "human"
        ):
            raise ValueError("需要具名人工裁决及时间")
        if label.get("answer_sha256") != hashlib.sha256(row["answer"].encode()).hexdigest():
            raise ValueError("答案版本不匹配")
        for field in FIELDS:
            value = label.get(field)
            if value is not None and (
                not isinstance(value, (int, float)) or isinstance(value, bool) or not 0 <= value <= 1
            ):
                raise ValueError("裁决须为0–1或null")
            if (
                field in ("human_accuracy", "unsupported_answer")
                and value is not None
                and value not in (0, 1)
            ):
                raise ValueError("答案准确/无支持答案标记须为0或1")
            result[key][field] = value
        result[key]["human_judgment"] = label
    return list(result.values())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    def read(path):
        return [json.loads(x) for x in path.read_text("utf-8-sig").splitlines() if x.strip()]

    rows = merge(read(args.raw), read(args.labels))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "scored.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), "utf-8"
    )
    (args.output / "summary.json").write_text(
        json.dumps(summarize(rows), ensure_ascii=False, indent=2), "utf-8"
    )
    (args.output / "summary_groups.json").write_text(
        json.dumps(
            {
                "answerable": summarize([r for r in rows if r.get("question_type") != "unanswerable"]),
                "refusal": summarize([r for r in rows if r.get("question_type") == "unanswerable"]),
            },
            ensure_ascii=False,
            indent=2,
        ),
        "utf-8",
    )
