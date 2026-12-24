import asyncio
from types import SimpleNamespace

import pytest

from research.paper_retrieval import original_text_ablation


def test_original_text_ablation_restores_real_store_even_when_query_fails():
    original = object()
    rag = SimpleNamespace(text_chunks=original)
    with pytest.raises(RuntimeError, match='query failure'):
        with original_text_ablation(rag, True) as disabled:
            assert rag.text_chunks is disabled
            assert asyncio.run(disabled.get_by_ids(['one', 'two'])) == [None, None]
            assert disabled.suppressed_ids == ['one', 'two']
            raise RuntimeError('query failure')
    assert rag.text_chunks is original
