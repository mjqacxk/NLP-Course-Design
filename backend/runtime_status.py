"""Local service readiness shared by application and research pages."""

from .models import ModelUnavailable
from .store import now


def runtime_status(store, rag, semantic):
    vector = semantic.status()
    graph = rag.index_status()
    llm = rag.provider.llm_client.status()
    graph_ready, graph_reason = rag.query_availability()
    semantic_reason = ""
    if vector["index"]["state"] != "ready":
        semantic_reason = "语义索引尚未就绪"
    else:
        try:
            semantic.client.require()
        except ModelUnavailable as exc:
            semantic_reason = str(exc)
    source = store.search_scope()
    return {
        **vector,
        "llm": llm,
        "knowledge_graph": graph,
        "graph_query_available": graph_ready,
        "graph_query_reason": graph_reason,
        "semantic_search_available": not semantic_reason,
        "semantic_search_reason": semantic_reason,
        "observed_at": now(),
        "connection_probe": "not_performed",
        "services": {
            "source": {"available": source["page_count"] > 0, "scope": source},
            "semantic": {"available": not semantic_reason, "reason": semantic_reason, "index": vector["index"]},
            "graph": {"available": graph_ready, "reason": graph_reason, "index": graph},
        },
    }
