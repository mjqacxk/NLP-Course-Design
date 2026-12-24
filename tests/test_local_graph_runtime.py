import pytest

from research.local_graph_runtime import make_rag
from research.local_reproduction_client_v2 import LocalModelSession


@pytest.mark.asyncio
async def test_official_constructor_accepts_a_persistent_client_with_a_real_thread_lock(tmp_path):
    client = LocalModelSession(tmp_path / 'inference')
    rag = make_rag(tmp_path / 'graph', 'fixture_constructor_only', client)
    await rag.initialize_storages()
    try:
        assert rag.summary_context_size == 4000 and rag.llm_model_max_async == 1
        assert client.stats()['requests'] == 0
    finally:
        await rag.finalize_storages()
