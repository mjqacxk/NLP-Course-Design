"""Independent LLM/Embedding clients composed for the official LightRAG core."""

from .context import operation_id as operation_id
from .embedding import EmbeddingClient, ModelUnavailable as ModelUnavailable
from .llm import DeepSeekClient


class Provider:
    def __init__(self, settings, *, llm_client=None, embedding_client=None):
        self.settings = settings
        self.llm_client = llm_client or DeepSeekClient(settings)
        self.embedding = embedding_client or EmbeddingClient(settings)

    @property
    def events(self):
        return self.llm_client.events + self.embedding.events

    @property
    def attempts(self):
        return self.llm_client.ledger.status()["requests"]

    def require(self):
        self.llm_client.require()
        self.embedding.require()

    def usage(self, op):
        events = [e for e in self.events if e["operation_id"] == op]

        def total(key):
            return sum(e[key] for e in events) if events and all(e[key] is not None for e in events) else None

        costs = {}
        for currency in {e.get("currency", "CNY") for e in events}:
            part = [e for e in events if e.get("currency", "CNY") == currency]
            costs[currency] = (
                sum(e["estimated_cost"] for e in part)
                if all(e["estimated_cost"] is not None for e in part)
                else None
            )
        return {
            "api_calls": len(events),
            "input_tokens": total("input_tokens"),
            "output_tokens": total("output_tokens"),
            "estimated_cost": next(iter(costs.values())) if len(costs) == 1 else None,
            "estimated_cost_by_currency": costs,
            "llm_requests": sum(e["kind"] == "llm" for e in events),
            "embedding_requests": sum(e["kind"] == "embedding" for e in events),
        }

    async def llm(self, prompt, system_prompt=None, history_messages=None, **kwargs):
        return await self.llm_client.llm(prompt, system_prompt, history_messages, **kwargs)

    async def embed(self, texts, **kwargs):
        return await self.embedding.embed(texts, **kwargs)
