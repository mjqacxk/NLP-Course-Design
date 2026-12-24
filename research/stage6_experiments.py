"""Plan or run ONLY a verified frozen human dataset. Default performs no model requests."""

import argparse
import asyncio
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import Settings
from backend.expansion import expansion_settings
from backend.parsing import digest
from backend.quality import fingerprint
from backend.rag import MODES
from backend.models import ModelUnavailable
from backend.store import Store, now
from research.run_experiments import validate_evidence, validate_scope
from research.stage5_experiments import check_formal, settings_for, make_campaign, execute, Service


class Stage6Service(Service):
    def authorize(self, action):
        path = self.s.llm_authorization
        grant = json.loads(path.read_text("utf-8")) if path.exists() else {}
        if (
            action != "query"
            or grant.get("approved") is not True
            or any(grant.get(k) != v for k, v in self.campaign.items())
        ):
            raise ModelUnavailable("第六阶段尚无匹配冻结题集、索引、代码和独立预算的新授权")


def persisted_usage(path, campaign_id, caps):
    used = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "cost": 0.0}
    if path.exists():
        with sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True) as db:
            spec = db.execute("SELECT spec FROM campaigns WHERE id=?", (campaign_id,)).fetchone()
            if spec and json.loads(spec[0]) != caps:
                raise ValueError("持久化预算配置与计划不匹配，请核对预算ID")
            for inp, out, cost, event in db.execute(
                "SELECT input_reserved,output_reserved,cost_reserved,event FROM requests WHERE campaign=?",
                (campaign_id,),
            ):
                e = json.loads(event) if event else {}
                known = e.get("input_tokens") is not None and e.get("output_tokens") is not None
                used["requests"] += 1
                used["input_tokens"] += e["input_tokens"] if known else inp
                used["output_tokens"] += e["output_tokens"] if known else out
                used["cost"] += (
                    e.get("estimated_cost") if known and e.get("estimated_cost") is not None else cost
                )
    return used


def load_frozen(root, version):
    manifests = list((root / "research/stage6/frozen").glob("*/manifest.json"))
    path = next(
        (p for p in manifests if json.loads(p.read_text("utf-8")).get("version_hash") == version), None
    )
    if path is None:
        raise ValueError("冻结版本不存在")
    manifest = json.loads(path.read_text("utf-8"))
    dataset = path.parent / manifest["data_file"]
    if hashlib.sha256(dataset.read_bytes()).hexdigest() != manifest["dataset_sha256"]:
        raise ValueError("冻结题集文件已改变，停止")
    records = [json.loads(line) for line in dataset.read_text("utf-8").splitlines() if line.strip()]
    if len(records) != manifest["count"]:
        raise ValueError("冻结题目数量不匹配")
    payload = {
        k: manifest[k] for k in ["schema", "kind", "index_id", "graph_sha256", "scope_pages", "scope_sha256"]
    }
    for key in ("evaluation_protocol", "indexed_text"):
        if key in manifest:
            payload[key] = manifest[key]
    payload["records"] = records
    if fingerprint(payload) != version:
        raise ValueError("冻结版本哈希不匹配，停止")
    if len({r["id"] for r in records}) != len(records) or len({r["question"] for r in records}) != len(
        records
    ):
        raise ValueError("冻结数据有重复题目或ID")
    if any(
        r.get("review_status") != "approved"
        or r.get("reviewer_kind") != "human"
        or not r.get("reviewer")
        or not r.get("reviewed_at")
        or not r.get("scoring_points")
        for r in records
    ):
        raise ValueError("冻结题集缺少明确人工批准或得分点")
    return manifest, records


def prepare(settings, store, version, *, modes=MODES, repeats=1, enabled=False):
    manifest, records = load_frozen(settings.root, version)
    if manifest["kind"] == "answerable":
        check_formal(records)
        from research.controlled_experiments import text_admission

        if text_admission([r for r in records if r.get("research")]):
            raise ValueError("文本主评测要求 OCR 及实际索引充分")
        if any(r["question_type"] == "unanswerable" for r in records):
            raise ValueError("可答与拒答集合不能混合")
    elif any(r["question_type"] != "unanswerable" for r in records):
        raise ValueError("拒答集合包含可答题")
    profile = expansion_settings(settings)
    if manifest["scope_sha256"] != fingerprint(
        sorted((p["document_id"], p["page"]) for p in (profile.kg_scope or {}).get("pages", []))
    ):
        raise ValueError("冻结知识库页范围与当前配置不一致")
    if profile.index_id != manifest["index_id"]:
        raise ValueError("冻结知识库版本与当前配置不一致")
    graph = (
        profile.data_dir
        / "indexes"
        / profile.index_id
        / profile.index_id
        / "graph_chunk_entity_relation.graphml"
    )
    if digest(graph) != manifest["graph_sha256"]:
        raise ValueError("图谱已改变，不能沿用冻结数据的实验计划")
    if "indexed_text" in manifest:
        from backend.review6 import indexed_text_identity

        if indexed_text_identity(store, profile.index_id) != manifest["indexed_text"]:
            raise ValueError("索引文本已改变，不能沿用冻结数据的实验计划")
    validate_evidence(records, store)
    validate_scope(records, store, profile)
    for row in records:
        for evidence in row["gold_evidence"]:
            doc = store.document(evidence["document_id"])
            if evidence.get("source_sha256") != doc["sha256"]:
                raise ValueError("审核来源版本不匹配")
    queries = len(records) * len(modes) * repeats
    s = settings_for(profile, queries, enabled)
    if s.llm_input_price is None or s.llm_output_price is None:
        raise ValueError("缺少单价，先在本地配置经核实的LLM输入/输出价格")
    campaign = make_campaign(s, records, modes, repeats, 20261031, "formal")
    for name in ["plan_hash", "llm_budget_id", "embedding_budget_id"]:
        campaign.pop(name, None)
    campaign.update(
        phase=6,
        dataset_version=version,
        dataset_kind=manifest["kind"],
        dataset_file_sha256=manifest["dataset_sha256"],
    )
    campaign["code"]["research/stage6_experiments.py"] = digest(Path(__file__))
    campaign["plan_hash"] = fingerprint(campaign)[:20]
    s.llm_budget_id = "stage6-" + campaign["plan_hash"] + "-llm"
    s.embed_budget_id = s.kg_embedding_budget_id = "stage6-" + campaign["plan_hash"] + "-bge"
    s.llm_authorization = s.data_dir / "stage6_experiment_authorization.json"
    campaign.update(llm_budget_id=s.llm_budget_id, embedding_budget_id=s.embed_budget_id)
    used = persisted_usage(s.data_dir / "llm_usage.sqlite", s.llm_budget_id, campaign["llm_caps"])
    embed_used = persisted_usage(
        s.data_dir / "kg_embedding_tokens.sqlite",
        s.embed_budget_id,
        {
            "requests": s.embed_max_calls,
            "input_tokens": s.kg_embedding_token_cap,
            "output_tokens": 0,
            "cost": 0,
            "currency": "CNY",
        },
    )
    expected_llm = sum((1 if mode == "naive" else 2) * len(records) * repeats for mode in modes)
    report = {
        "prepared_at": now(),
        "status": "awaiting_new_explicit_budget_approval",
        "dataset_version": version,
        "dataset_kind": manifest["kind"],
        "approved_questions": len(records),
        "queries": queries,
        "expected_llm_requests": expected_llm,
        "estimated_input_tokens": [queries * 4000, queries * 9000],
        "estimated_output_tokens": [queries * 300, queries * 1000],
        "estimated_usd_no_cache": [
            round((queries * 4000 * s.llm_input_price + queries * 300 * s.llm_output_price) / 1e6, 6),
            round((queries * 9000 * s.llm_input_price + queries * 1000 * s.llm_output_price) / 1e6, 6),
        ],
        "pricing_note": "Uses locally configured USD/million-token prices; recheck official pricing before requesting budget approval.",
        "concurrency": 1,
        "max_retries_per_request": 1,
        "campaign": campaign,
        "persistent_llm_usage": used,
        "persistent_embedding_usage": embed_used,
        "model_calls_started": False,
        "budget_note": "Separate stage6 campaign; persisted requests/token/cost caps include retries. Concurrency1; HTTP retry<=1; unknown usage keeps reservation. No old balance reused.",
    }
    target = settings.root / "research/stage6/plans" / campaign["plan_hash"]
    target.mkdir(parents=True, exist_ok=True)
    (target / "proposal.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    return s, report, records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--allow-model-calls", action="store_true")
    args = parser.parse_args()
    s, report, records = prepare(
        Settings(),
        Store(Settings().data_dir),
        args.version,
        modes=args.modes,
        repeats=args.repeats,
        enabled=args.allow_model_calls,
    )
    print(json.dumps(report, ensure_ascii=False))
    if args.allow_model_calls:
        asyncio.run(
            execute(
                s,
                Store(s.data_dir),
                records,
                report["campaign"],
                s.root / "research/stage6/runs" / report["campaign"]["plan_hash"],
                service_factory=Stage6Service,
            )
        )


if __name__ == "__main__":
    main()
