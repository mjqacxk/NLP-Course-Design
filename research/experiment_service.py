"""Fresh experiment campaign: never consumes phase-three or stage-four construction budgets."""

import copy
import json

from backend.models import Provider, ModelUnavailable
from backend.pilot import graph_embedding
from backend.quality import fingerprint
from backend.rag import RAGService


def experiment_settings(base, query_count, enabled):
    s = copy.copy(base)
    s.enabled = s.embed_enabled = s.kg_embedding_enabled = enabled
    s.llm_budget_id = "stage4-course-comparison-llm-v1"
    s.embed_budget_id = s.kg_embedding_budget_id = "stage4-course-comparison-bge-v1"
    s.max_calls = min(1500, max(3, query_count * 3))
    s.llm_input_cap = s.max_calls * 8000
    s.llm_output_cap = s.max_calls * 1500
    s.llm_usd_cap = round(
        (s.llm_input_cap * s.llm_input_price + s.llm_output_cap * s.llm_output_price) / 1e6, 6
    )
    s.embed_max_calls = s.kg_embedding_max_calls = query_count * 4
    s.kg_embedding_token_cap = query_count * 1200
    s.embed_max_retries = s.llm_retries = 1
    s.llm_authorization = s.data_dir / "stage4_experiment_authorization.json"
    return s


def campaign_plan(s, manifest):
    caps = {
        "requests": s.max_calls,
        "input_tokens": s.llm_input_cap,
        "output_tokens": s.llm_output_cap,
        "cost": s.llm_usd_cap,
        "currency": "USD",
        "input_price": s.llm_input_price,
        "output_price": s.llm_output_price,
        "cache_hit_price": s.llm_cache_price,
    }
    return {
        "index_id": s.index_id,
        "llm_spec": s.llm_spec,
        "llm_caps": caps,
        "llm_budget_id": s.llm_budget_id,
        "embedding_budget_id": s.embed_budget_id,
        "embedding_caps": {
            "requests": s.embed_max_calls,
            "input_tokens": s.kg_embedding_token_cap,
            "cost_cny": 0,
        },
        "dataset_sha256": manifest["dataset_sha256"],
        "experiment_hash": fingerprint({k: v for k, v in manifest.items() if k != "created_at"}),
        "actions": ["query"],
    }


class ExperimentService(RAGService):
    def __init__(self, s, store, campaign):
        super().__init__(s, store, provider=Provider(s, embedding_client=graph_embedding(s)))
        self.testing = False
        self.campaign = campaign

    def authorize(self, action):
        grant = (
            json.loads(self.s.llm_authorization.read_text("utf-8"))
            if self.s.llm_authorization.exists()
            else {}
        )
        if (
            grant.get("approved") is not True
            or action != "query"
            or any(grant.get(k) != v for k, v in self.campaign.items())
        ):
            raise ModelUnavailable(
                "尚无匹配当前人工数据集、索引和独立比较实验预算的新授权；不会借用构图或上一阶段额度"
            )
