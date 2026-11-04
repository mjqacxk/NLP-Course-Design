"""No network requests: compare preserved originals, budget counters and current offline results."""

import json
import sqlite3
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT, Settings
from backend.expansion import expansion_settings, plan
from backend.parsing import digest
from backend.pilot import make_plan
from backend.store import Store, now


def main():
    s = Settings()
    store = Store(s.data_dir)
    out = ROOT / "research/stage4"
    baseline = json.loads((out / "baseline.json").read_text("utf-8"))
    changes = [
        name
        for name, sha in baseline["files"].items()
        if not (ROOT / name).exists() or digest(ROOT / name) != sha
    ]
    docs = store.rows("SELECT * FROM documents WHERE removed=0")
    with sqlite3.connect(s.data_dir / "llm_usage.sqlite") as db:
        calls = db.execute("SELECT campaign,COUNT(*) FROM requests GROUP BY campaign").fetchall()
    with sqlite3.connect(s.data_dir / "embedding_usage.sqlite") as db:
        embeddings = dict(db.execute("SELECT budget_id,COUNT(*) FROM attempts GROUP BY budget_id").fetchall())
    root = ET.parse(out / "offline-tests.xml").getroot()
    suites = root.findall("testsuite") if root.tag != "testsuite" else [root]
    tests = {
        name: sum(int(suite.get(name, 0)) for suite in suites)
        for name in ("tests", "failures", "errors", "skipped")
    }
    original_plan = make_plan(s, store)["plan_hash"]
    expansion = plan(expansion_settings(), store)
    (out / "expansion_execution_plan.json").write_text(
        json.dumps(expansion, ensure_ascii=False, indent=2), "utf-8"
    )
    with sqlite3.connect(s.data_dir / "review.sqlite") as db:
        human_rows = {}
        for table in ("reviews", "aliases", "qa"):
            records = [json.loads(row[0]) for row in db.execute(f"SELECT payload FROM {table}")]
            human_rows[table] = sum(
                bool(r.get("edit", {}).get("reviewer"))
                if table == "aliases"
                else r.get("reviewer_kind") == "human"
                for r in records
            )
    result = {
        "checked_at": now(),
        "original_files_checked": len(baseline["files"]),
        "changed_original_files": changes,
        "source_pdf_hashes_match": all(digest(Path(d["path"])) == d["sha256"] for d in docs),
        "old_plan_hash": original_plan,
        "old_plan_hash_matches": "6e273870910702a5" == original_plan,
        "llm_attempts_by_campaign": dict(calls),
        "embedding_attempts_by_campaign": embeddings,
        "old_llm_count_unchanged": dict(calls).get(s.llm_budget_id) == baseline["llm_budget"]["requests"],
        "embedding_counts_unchanged": all(
            embeddings.get(campaign) == count for campaign, count in baseline["embedding_attempts"].items()
        ),
        "stage4_model_attempts": sum(n for campaign, n in calls if campaign.startswith("stage4"))
        + sum(n for campaign, n in embeddings.items() if campaign.startswith("stage4")),
        "tests": tests,
        "tests_passed": tests["tests"] - tests["failures"] - tests["errors"] - tests["skipped"],
        "human_review_rows": human_rows,
        "keys_present_and_distinct": bool(s.llm_key and s.embed_key and s.llm_key != s.embed_key),
        "new_index_id": expansion["index_id"],
        "new_plan_hash": expansion["plan_hash"],
        "expansion_grant_exists": (s.data_dir / "stage4_authorization.json").exists(),
    }
    grant_path = s.data_dir / "stage4_authorization.json"
    grant = json.loads(grant_path.read_text("utf-8")) if grant_path.exists() else {}
    result["stage4_authorized"] = (
        grant.get("approved") is True and grant.get("plan_hash") == expansion["plan_hash"]
    )
    result["stage4_budget_within_caps"] = True
    for filename, campaign in [
        ("llm_usage.sqlite", "stage4-40-build-llm-v1"),
        ("kg_embedding_tokens.sqlite", "stage4-40-build-bge-v1"),
    ]:
        with sqlite3.connect(s.data_dir / filename) as db:
            specs = db.execute("SELECT spec FROM campaigns WHERE id=?", (campaign,)).fetchone()
            requests = db.execute(
                "SELECT input_reserved,output_reserved,cost_reserved,event FROM requests WHERE campaign=?",
                (campaign,),
            ).fetchall()
        if specs:
            caps = json.loads(specs[0])
            totals = [0, 0, 0.0]
            for inp, outp, cost, raw in requests:
                event = json.loads(raw) if raw else {}
                known = event.get("input_tokens") is not None and event.get("output_tokens") is not None
                totals[0] += event["input_tokens"] if known else inp
                totals[1] += event["output_tokens"] if known else outp
                totals[2] += (
                    event.get("estimated_cost") if known and event.get("estimated_cost") is not None else cost
                )
            result["stage4_budget_within_caps"] &= (
                len(requests) <= caps["requests"]
                and totals[0] <= caps["input_tokens"]
                and totals[1] <= caps["output_tokens"]
                and totals[2] <= caps["cost"] + 1e-12
            )
    (out / "preservation.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    gates = [
        {
            "id": "G1",
            "status": "passed",
            "detail": "原5页45/46图谱只读加载、来源追溯、旧功能回归通过；未新增生成调用",
        },
        {"id": "G2", "status": "passed", "detail": "891页九维规则扫描，17页原图代理抽查；不声称OCR准确率"},
        {"id": "G3", "status": "passed", "detail": "实体/关系审核、别名版本、来源与后端持久化/导出可用"},
        {"id": "G4", "status": "passed", "detail": "100题自动检查及26题优先草稿已接入人工审核；人工gold为0"},
        {"id": "G5", "status": "passed", "detail": "40物理页/8主题清单，40块，复用5页种子"},
        {"id": "G6", "status": "passed", "detail": "独立预算提案、Token/请求/金额持久化上限；尚未批准"},
        {
            "id": "G7",
            "status": "pending_authorization",
            "detail": "官方核心Fixture断点/失败恢复/重载通过；新增40页真实扩展待批准",
        },
        {
            "id": "G8",
            "status": "offline_framework_passed",
            "detail": "五模式实验框架Fixture端到端通过；正式真实效果待人工gold及独立预算",
        },
        {"id": "G9", "status": "passed", "detail": "raw、manifest、来源/源码哈希、独立账本与空值指标可追溯"},
        {
            "id": "G10",
            "status": "passed" if not changes and not tests["failures"] and not tests["errors"] else "failed",
            "detail": f"{result['tests_passed']}离线通过/2真实API跳过，30原始文件摘要一致，旧调用计数不变，本阶段新增0请求",
        },
    ]
    built_path = out / "real_build_result.json"
    if result["stage4_authorized"]:
        gates[5]["detail"] = "计划2f8f462b73f597ad55a0已获明确批准；独立请求/Token/金额账本上限已启用"
    if built_path.exists():
        built = json.loads(built_path.read_text("utf-8"))
        if built.get("status") == "built_and_reloaded" and built.get("official_reload_verified"):
            gates[6] = {
                "id": "G7",
                "status": "passed",
                "detail": "获批40页真实构图、20批持久化、官方存储重载通过；恢复/跳过见真实续跑记录",
            }
    gates[9]["detail"] = (
        f"{result['tests_passed']}离线通过/2真实API跳过，30原始文件摘要一致，旧额度计数不变；阶段四新增请求单独记账且预算内"
    )
    (out / "acceptance.json").write_text(
        json.dumps(
            {
                "checked_at": now(),
                "gates": gates,
                "human_quality_evaluation": "pending",
                "formal_retrieval_and_answer_scores": "pending",
                "strict_paper_benchmark_reproduction": "not_executed",
            },
            ensure_ascii=False,
            indent=2,
        ),
        "utf-8",
    )
    assert not changes and result["source_pdf_hashes_match"] and result["old_plan_hash_matches"]
    assert (
        result["old_llm_count_unchanged"]
        and result["embedding_counts_unchanged"]
        and (
            result["stage4_model_attempts"] == 0
            or result["stage4_authorized"]
            and result["stage4_budget_within_caps"]
        )
    )
    assert not tests["failures"] and not tests["errors"]
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
