"""Isolated official-core adapter for public Naive/LightRAG method checks.

Callbacks must be explicitly supplied by a caller; this module reads no credentials.
It does not implement RQ-RAG, HyDE or GraphRAG, nor certify paper-version parity.
"""

import json
from pathlib import Path

import tiktoken

from research.public_benchmark import sha256, write_json
from research.paper_protocol import content_hash


class PublicCore:
    def __init__(self, folder, *, corpus_version, llm, embed, llm_model, embedding_model, dimension,
                 chunk_tokens=1200, overlap_tokens=100, gleaning=1, context_tokens=6000):
        if not corpus_version or not llm_model or not embedding_model or dimension < 1:
            raise ValueError('Explicit corpus/model identity required')
        if chunk_tokens < 1 or not 0 <= overlap_tokens < chunk_tokens:
            raise ValueError('Invalid public core chunking')
        self.folder, self.llm, self.embed = Path(folder), llm, embed
        self.spec = {'corpus_version': corpus_version, 'llm_model': llm_model, 'embedding_model': embedding_model,
                     'dimension': dimension, 'chunk_tokens': chunk_tokens, 'overlap_tokens': overlap_tokens,
                     'gleaning': gleaning, 'context_tokens': context_tokens, 'tokenizer': 'cl100k_base',
                     'official_core': 'lightrag-hku==1.5.7', 'paper_result_version_confirmed': False,
                     'retrieval': {'top_k': 10, 'chunk_top_k': 8, 'rerank': False}, 'cache': False,
                     'code_sha256': sha256(Path(__file__))}
        self.workspace = content_hash(self.spec)[:24]
        self.rag = None
        self.encoder = tiktoken.get_encoding('cl100k_base')
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / 'manifest.json'
        if path.exists() and json.loads(path.read_text('utf-8')) != self.spec:
            raise ValueError('Public runner configuration changed; use another workspace')
        write_json(path, self.spec)
        self.source_file = self.folder / 'sources.json'
        self.sources = json.loads(self.source_file.read_text('utf-8')) if self.source_file.exists() else {}

    async def get(self):
        if self.rag is not None:
            return self.rag
        from lightrag import LightRAG
        from lightrag.utils import EmbeddingFunc

        self.rag = LightRAG(working_dir=str(self.folder / 'storage'), workspace=self.workspace,
                           llm_model_func=self.llm, llm_model_name=self.spec['llm_model'],
                           embedding_func=EmbeddingFunc(embedding_dim=self.spec['dimension'], max_token_size=8192,
                                                        func=self.embed, model_name=self.spec['embedding_model'], send_dimensions=False),
                           llm_model_max_async=1, embedding_func_max_async=1, max_parallel_insert=1,
                           entity_extract_max_gleaning=self.spec['gleaning'], enable_llm_cache=False,
                           max_total_tokens=self.spec['context_tokens'], addon_params={'language': 'English'})
        await self.rag.initialize_storages()
        return self.rag

    def chunks(self, document_id, text):
        from lightrag.utils import sanitize_text_for_encoding
        from lightrag.utils_pipeline import make_custom_chunk_id

        tokens = self.encoder.encode(text, disallowed_special=())
        result = []
        step = self.spec['chunk_tokens'] - self.spec['overlap_tokens']
        for start in range(0, len(tokens), step):
            end = min(start + self.spec['chunk_tokens'], len(tokens))
            content = sanitize_text_for_encoding(self.encoder.decode(tokens[start:end]))
            result.append({'chunk_id': make_custom_chunk_id(document_id, content), 'document_id': document_id,
                           'token_start': start, 'token_end': end, 'text': content,
                           'source_text_sha256': content_hash(text)})
            if end == len(tokens):
                break
        return result

    async def index_document(self, document_id, text):
        if not document_id or not text.strip():
            raise ValueError('Document identity and text required')
        rag = await self.get()
        chunks = self.chunks(document_id, text)
        prior = [row for row in self.sources.values() if row['document_id'] == document_id]
        if prior:
            if {row['chunk_id']: row for row in prior} != {row['chunk_id']: row for row in chunks}:
                raise ValueError('Document changed in an existing public index')
            return {'document_id': document_id, 'chunks': len(chunks), 'reused': True}
        await rag.ainsert_custom_chunks(text, [row['text'] for row in chunks], doc_id=document_id)
        for row in chunks:
            self.sources[row['chunk_id']] = row
        write_json(self.source_file, self.sources)
        return {'document_id': document_id, 'chunks': len(chunks), 'reused': False}

    async def retrieve(self, question, method):
        if method not in {'naive', 'lightrag'}:
            raise ValueError('This adapter implements only official naive and hybrid LightRAG retrieval')
        from lightrag import QueryParam

        rag = await self.get()
        mode = 'naive' if method == 'naive' else 'hybrid'
        raw = await rag.aquery_data(question, QueryParam(mode=mode, top_k=10, chunk_top_k=8,
                                                        max_total_tokens=self.spec['context_tokens'], enable_rerank=False))
        if raw.get('status') != 'success':
            raise ValueError('Official public retrieval failed: ' + raw.get('message', 'unknown'))
        citations = []
        for chunk in raw.get('data', {}).get('chunks', []):
            if chunk.get('chunk_id') not in self.sources:
                raise ValueError('Official retrieval returned an untracked public chunk')
            citations.append({**self.sources[chunk['chunk_id']], 'reference_id': chunk.get('reference_id')})
        return {'method': method, 'official_mode': mode, 'corpus_version': self.spec['corpus_version'],
                'workspace': self.workspace, 'data': raw.get('data', {}), 'citations': citations,
                'metadata': raw.get('metadata', {})}

    async def close(self):
        if self.rag is not None:
            await self.rag.finalize_storages()
            self.rag = None
