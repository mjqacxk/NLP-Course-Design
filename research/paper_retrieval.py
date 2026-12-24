"""Explicit native query-branch ablations, without changing stored knowledge."""

from contextlib import contextmanager

MODES = {'full': 'hybrid', 'without_high': 'local', 'without_low': 'global', 'without_original': 'hybrid'}
QUERY = {'top_k': 10, 'chunk_top_k': 8, 'max_entity_tokens': 800, 'max_relation_tokens': 800, 'max_total_tokens': 4000}


class OriginalTextDisabled:
    """Ablation operator: original text cannot be read; other storage stays real."""

    def __init__(self, storage):
        self.storage = storage
        self.suppressed_ids = []

    def __getattr__(self, name):
        return getattr(self.storage, name)

    async def get_by_id(self, key):
        self.suppressed_ids.append(key)
        return None

    async def get_by_ids(self, keys):
        self.suppressed_ids.extend(keys)
        return [None for _ in keys]


@contextmanager
def original_text_ablation(rag, enabled):
    original = rag.text_chunks
    disabled = OriginalTextDisabled(original) if enabled else None
    if disabled:
        rag.text_chunks = disabled
    try:
        yield disabled
    finally:
        rag.text_chunks = original


async def retrieve(rag, question, variant='full', *, generate=False):
    from lightrag import QueryParam
    if variant not in MODES:
        raise ValueError('Unknown native ablation')
    params = QueryParam(mode=MODES[variant], enable_rerank=False, stream=False, **QUERY)
    with original_text_ablation(rag, variant == 'without_original') as disabled:
        value = await (rag.aquery_llm(question, params) if generate else rag.aquery_data(question, params))
        if disabled and value.get('data', {}).get('chunks'):
            raise ValueError('Original source text leaked through the graph-only ablation')
        value['ablation_trace'] = {'variant': variant, 'official_mode': MODES[variant],
                                   'suppressed_original_ids': disabled.suppressed_ids if disabled else [],
                                   'persistent_index_changed': False,
                                   'candidate_vector_work_may_remain': variant == 'without_original'}
        return value
