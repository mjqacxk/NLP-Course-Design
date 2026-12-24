"""Actual shared-corpus local BGE/LightRAG preflight; no cloud fallback."""

import argparse
import asyncio
import copy
import json
import time
from pathlib import Path

import networkx as nx
import tiktoken

from backend.config import ROOT
from research.chronology_study import read
from research.hotpot_model_pilot import now, write_json
from research.local_reproduction_client import ANSWER_SCHEMA, LocalReproductionClient
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.text_runners import DenseTextIndex

CAPS = {'requests': 4000, 'input_tokens': 24_000_000, 'output_tokens': 2_500_000}
SYSTEM = ('Answer using only the supplied original passages. Return a JSON object with answer (a short name, '
          'number, yes/no, or insufficient evidence) and citations (the source IDs used). '
          'Resolve the question subject and requested answer type carefully. Do not invent facts or source IDs.')


def prepare(root=ROOT):
    source = root / 'data/large_local_studies/6467fa8d4c61772668098782/questions.json'
    questions = read(source)
    encoder = tiktoken.get_encoding('cl100k_base')
    documents, seen = [], set()
    for question in questions:
        for document in question['documents']:
            if document['id'] in seen:
                continue
            seen.add(document['id'])
            text = document['title'] + '\n' + document['text']
            if len(encoder.encode(text, disallowed_special=())) > 1200:
                continue
            documents.append({'document_id': content_hash([document['id'], text])[:24],
                              'title': document['title'], 'text': text, 'origin_id': document['id'],
                              'text_sha256': content_hash(text)})
            if len(documents) == 200:
                break
        if len(documents) == 200:
            break
    if len(documents) != 200:
        raise ValueError('Preflight requires 200 already-exposed original chunks')
    spec = {'scope': 'Development preflight only, shared 200 original paragraphs, not independent test or full paper reproduction',
            'source_sha256': sha256(source), 'documents_sha256': content_hash(documents),
            'llm': read(root / 'data/local_runtime/runtime_spec.json')['model'],
            'embedding': read(root / 'research/completion/local_embedding_spec.json'),
            'local_caps': CAPS, 'official_lightrag': '1.5.7', 'chunk_tokens': 1200, 'overlap': 100, 'gleaning': 1,
            'json_extraction': True, 'schema_constrained_decoding': True, 'max_records': 24, 'max_entities': 12,
            'concurrency': 1, 'code_sha256': {name: sha256(root / name) for name in (
                'research/reproduction_preflight.py', 'research/local_reproduction_client.py',
                'research/reproduction_io.py', 'research/text_runners.py')},
            'cloud_calls_allowed': False}
    ident = content_hash(spec)[:24]
    folder = root / 'data/reproduction_local' / ident
    protocol = folder / 'protocol.json'
    if protocol.exists():
        if read(protocol)['spec'] != spec:
            raise ValueError('Preflight protocol differs')
    else:
        write_json(protocol, {'id': ident, 'spec': spec, 'frozen_at': now()})
    write_json(folder / 'documents.json', documents)
    write_json(folder / 'questions.json', questions[:5])
    write_json(root / 'research/completion/preflight_pointer.json', {'id': ident, 'folder': folder.relative_to(root).as_posix()})
    return folder


class SharedGraph:
    def __init__(self, folder, client, documents):
        self.folder, self.client, self.documents, self.rag = Path(folder), client, documents, None

    async def get(self):
        if self.rag is not None:
            return self.rag
        from lightrag import LightRAG
        from lightrag.utils import EmbeddingFunc

        async def llm_callback(*args, **kwargs):
            return await self.client.llm(*args, **kwargs)

        async def embedding_callback(*args, **kwargs):
            return await self.client.embed(*args, **kwargs)

        self.rag = LightRAG(working_dir=str(self.folder / 'graph'), workspace='shared200',
                           llm_model_func=llm_callback, llm_model_name='qwen3-4b-q4km',
                           embedding_func=EmbeddingFunc(embedding_dim=1024, max_token_size=8192,
                                                        func=embedding_callback, model_name='bge-m3-fp16-local', send_dimensions=False),
                           llm_model_max_async=1, embedding_func_max_async=1, max_parallel_insert=1,
                           embedding_batch_num=4, entity_extract_max_gleaning=1,
                           entity_extraction_use_json=True, entity_extract_max_records=24, entity_extract_max_entities=12,
                           enable_llm_cache=False, default_llm_timeout=300, default_embedding_timeout=120,
                           max_total_tokens=4000, addon_params={'language': 'English'})
        await self.rag.initialize_storages()
        return self.rag

    async def build(self, limit=200):
        rag = await self.get()
        for index, document in enumerate(self.documents[:limit]):
            stamp = self.folder / 'indexed' / (document['document_id'] + '.json')
            if not stamp.exists():
                began = time.perf_counter()
                await rag.ainsert_custom_chunks(document['text'], [document['text']], doc_id=document['document_id'])
                write_json(stamp, {'document_id': document['document_id'], 'input_sha256': document['text_sha256'],
                                  'elapsed_s': time.perf_counter() - began, 'completed_at': now()})
            print(json.dumps({'stage': 'shared_graph', 'document': index + 1, 'total': limit}), flush=True)
            status(self.folder)

    async def retrieve(self, question, mode):
        from lightrag import QueryParam
        rag = await self.get()
        value = await rag.aquery_data(question, QueryParam(mode=mode, top_k=10, chunk_top_k=8,
                                                          max_total_tokens=4000, enable_rerank=False))
        return value

    async def close(self):
        if self.rag is not None:
            await self.rag.finalize_storages()
            self.rag = None


def status(folder):
    client = LocalReproductionClient(folder / 'inference', caps=CAPS)
    graph_path = folder / 'graph/shared200/graph_chunk_entity_relation.graphml'
    report = {'id': folder.name, 'checked_at': now(), 'development_only': True,
              'documents_planned': 200, 'graph_documents_indexed': len(list((folder / 'indexed').glob('*.json'))),
              'query_records': len(list((folder / 'queries').glob('*.json'))), 'usage': client.stats(),
              'graph_entities': None, 'graph_relations': None, 'paid_api_requests': 0}
    if graph_path.exists():
        graph = nx.read_graphml(graph_path)
        report.update(graph_entities=len(graph), graph_relations=graph.number_of_edges())
    write_json(folder / 'summary.json', report)
    write_json(ROOT / 'research/completion/preflight_status.json', report)
    return report


async def execute(folder, command, limit=200):
    protocol = read(folder / 'protocol.json')
    if any(sha256(ROOT / name) != checksum for name, checksum in protocol['spec']['code_sha256'].items()):
        raise ValueError('Frozen preflight code changed')
    documents = read(folder / 'documents.json')
    if content_hash(documents) != protocol['spec']['documents_sha256']:
        raise ValueError('Frozen development input changed')
    client = LocalReproductionClient(folder / 'inference', caps=CAPS)
    if command == 'dense':
        dense = DenseTextIndex(folder / 'dense', corpus_version=content_hash(documents),
                                embed=client.embed, embedding_model='bge-m3-fp16-local', dimension=1024,
                                chunk_tokens=1200, overlap_tokens=100)
        for index, document in enumerate(documents):
            await dense.index_document(document['document_id'], document['text'])
            if (index + 1) % 20 == 0:
                print(json.dumps({'stage': 'dense', 'documents': index + 1}), flush=True)
        for question in read(folder / 'questions.json'):
            for method in ('naive', 'hyde'):
                path = folder / 'queries' / (question['id'] + '-' + method + '.json')
                if path.exists():
                    continue
                retrieval = await dense.retrieve(question['question'], method, generate=client.llm)
                write_json(path, {'question': question, 'retrieval': retrieval, 'recorded_at': now()})
        write_json(folder / 'dense_complete.json', {'documents': 200, 'completed_at': now()})
    elif command in ('graph', 'query'):
        shared = SharedGraph(folder, client, documents)
        try:
            if command == 'graph':
                await shared.build(limit)
            else:
                for question in read(folder / 'questions.json'):
                    for mode in ('naive', 'local', 'global', 'hybrid', 'mix'):
                        path = folder / 'queries' / (question['id'] + '-' + mode + '-official.json')
                        if path.exists():
                            continue
                        began = time.perf_counter()
                        retrieval = await shared.retrieve(question['question'], mode)
                        write_json(path, {'question': question, 'official_mode': mode, 'retrieval': retrieval,
                                          'elapsed_s': time.perf_counter() - began, 'recorded_at': now()})
        finally:
            await shared.close()
    elif command == 'schema':
        successes = []
        for question in read(folder / 'questions.json'):
            by_title = {document['title']: document for document in question['documents']}
            evidence = [{'id': 'S' + str(i), 'title': title, 'text': doc['text']} for i, (title, doc) in enumerate(by_title.items())][:2]
            schema = copy.deepcopy(ANSWER_SCHEMA)
            schema['properties']['citations']['items'] = {'type': 'string', 'enum': [row['id'] for row in evidence]}
            output = await asyncio.to_thread(client.chat, [{'role': 'system', 'content': SYSTEM},
                                                          {'role': 'user', 'content': json.dumps({'question': question['question'], 'evidence': evidence})}],
                                            schema=schema, max_tokens=256)
            parsed = json.loads(output)
            successes.append({'question_id': question['id'], 'parsed': parsed,
                              'citation_identity_valid': set(parsed['citations']) <= {row['id'] for row in evidence}})
        write_json(folder / 'schema_probe.json', {'development_only': True, 'rows': successes,
                                                'valid': sum(row['citation_identity_valid'] for row in successes)})
    return status(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'dense', 'graph', 'query', 'schema', 'status'))
    parser.add_argument('--limit', type=int, default=200)
    args = parser.parse_args()
    folder = prepare()
    if args.command in ('prepare', 'status'):
        result = status(folder)
    else:
        from research.stage5_experiments import run_lock
        with run_lock(folder):
            result = asyncio.run(execute(folder, args.command, args.limit))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
