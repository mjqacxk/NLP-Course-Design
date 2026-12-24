"""Explicit local graph construction with callbacks safe for dataclass copying."""

import copy

OPTIONS = {'llm_model_name': 'qwen3-4b-q4km', 'llm_model_max_async': 1, 'embedding_func_max_async': 1,
           'max_parallel_insert': 1, 'embedding_batch_num': 4, 'entity_extract_max_gleaning': 1,
           'entity_extraction_use_json': True, 'entity_extract_max_records': 24, 'entity_extract_max_entities': 12,
           'enable_llm_cache': False, 'default_llm_timeout': 300, 'default_embedding_timeout': 120,
           'max_total_tokens': 4000, 'summary_context_size': 4000, 'addon_params': {'language': 'English'}}


def make_rag(working_dir, workspace, client):
    from lightrag import LightRAG
    from lightrag.utils import EmbeddingFunc

    # LightRAG deep-copies EmbeddingFunc while building global_config. Passing a
    # bound client method would also copy its persistent RLock and fail before
    # inference. Functions retain the client through closures, as native runs do.
    async def llm(*args, **kwargs):
        return await client.llm(*args, **kwargs)

    async def embed(*args, **kwargs):
        return await client.embed(*args, **kwargs)

    return LightRAG(working_dir=str(working_dir), workspace=workspace, llm_model_func=llm,
                   embedding_func=EmbeddingFunc(embedding_dim=1024, max_token_size=8192, func=embed,
                                                model_name='bge-m3-fp16-local', send_dimensions=False), **copy.deepcopy(OPTIONS))
