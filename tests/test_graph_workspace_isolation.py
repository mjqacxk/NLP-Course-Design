import pytest

from backend.isolated_graph import isolated_rag


@pytest.mark.asyncio
async def test_official_storage_does_not_cross_directories_in_one_process(tmp_path):
    class NoInference:
        async def llm(self, *args, **kwargs):
            raise AssertionError('Storage-only test must not infer')

        async def embed(self, *args, **kwargs):
            raise AssertionError('Storage-only test must not embed')
    first = isolated_rag(tmp_path / 'one', 'chapter', NoInference())
    second = isolated_rag(tmp_path / 'two', 'chapter', NoInference())
    await first.initialize_storages()
    await second.initialize_storages()
    try:
        await first.text_chunks.upsert({'fixture-a': {'content': '[FIXTURE] one', 'tokens': 2,
            'full_doc_id': 'fixture-doc', 'chunk_order_index': 0}})
        assert (await first.text_chunks.get_by_id('fixture-a'))['content'] == '[FIXTURE] one'
        assert await second.text_chunks.get_by_id('fixture-a') is None
    finally:
        await first.finalize_storages()
        await second.finalize_storages()
