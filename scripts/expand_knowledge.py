"""Default is a zero-cost plan. No old quota is inherited."""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.expansion import expansion_settings, plan, seed_workspace, build
from backend.store import Store, now


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepare-seed", action="store_true")
    p.add_argument("--allow-model-calls", action="store_true")
    p.add_argument("--record-approval", metavar="EXACT_PLAN_HASH")
    p.add_argument("--resume-failed", action="store_true")
    p.add_argument("--stop-after", type=int)
    args = p.parse_args()
    s = expansion_settings(enabled=args.allow_model_calls)
    store = Store(s.data_dir)
    current = plan(s, store)
    out = s.root / "research/stage4/expansion_execution_plan.json"
    out.write_text(json.dumps(current, ensure_ascii=False, indent=2), "utf-8")
    if args.record_approval:
        if args.record_approval != current["plan_hash"]:
            p.error("批准哈希与当前计划不同")
        s.llm_authorization.write_text(
            json.dumps(
                {
                    **current,
                    "approved": True,
                    "approved_at": now(),
                    "authorization_basis": "Explicit user approval of this exact stage-four plan",
                },
                ensure_ascii=False,
                indent=2,
            ),
            "utf-8",
        )
    if args.prepare_seed:
        print(json.dumps(seed_workspace(s, store), ensure_ascii=False))
    if args.allow_model_calls:
        print(
            json.dumps(
                asyncio.run(build(s, store, resume_failed=args.resume_failed, stop_after=args.stop_after)),
                ensure_ascii=False,
            )
        )
    else:
        print(
            json.dumps(
                {
                    "status": "zero_cost_plan",
                    "plan_hash": current["plan_hash"],
                    "index_id": s.index_id,
                    "batches": len(current["batches"]),
                    "new_chunks": sum(len(b["chunk_ids"]) for b in current["batches"]),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
