"""Real local GraphRAG 0.3.6 extraction, Leiden, reports and global map/reduce."""

import argparse
import asyncio
import copy
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace

from research.local_reproduction_client import ENTITY_SCHEMA, LocalReproductionClient, object_schema
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json

ROOT = Path(__file__).resolve().parents[1]
REPORT_SCHEMA = object_schema({'title': {'type': 'string'}, 'summary': {'type': 'string'},
                              'rating': {'type': 'number', 'minimum': 0, 'maximum': 10},
                              'rating_explanation': {'type': 'string'},
                              'findings': {'type': 'array', 'maxItems': 6, 'items': object_schema({
                                  'summary': {'type': 'string'}, 'explanation': {'type': 'string'}})}})
MAP_SCHEMA = object_schema({'points': {'type': 'array', 'maxItems': 6, 'items': object_schema({
    'description': {'type': 'string'}, 'score': {'type': 'number', 'minimum': 0, 'maximum': 100}})}})


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def tuples(value):
    def clean(text):
        return str(text).replace('"', '').replace('<|>', ' ').replace('##', ' ')
    records = [f'("entity"<|>"{clean(row["name"])}"<|>"{clean(row["type"])}"<|>"{clean(row["description"])}")'
               for row in value['entities']]
    records += [f'("relationship"<|>"{clean(row["source"])}"<|>"{clean(row["target"])}"<|>"{clean(row["description"])}"<|>{row["weight"]})'
                for row in value['relationships']]
    return '##'.join(records) + '##<|COMPLETE|>'


async def run(limit):
    import networkx as nx
    import tiktoken
    from graspologic.partition import hierarchical_leiden
    from graphrag.index.graph.extractors.graph.graph_extractor import GraphExtractor
    from graphrag.index.graph.extractors.community_reports.community_reports_extractor import CommunityReportsExtractor
    from graphrag.model import CommunityReport
    from graphrag.query.llm.base import BaseLLM
    from graphrag.query.structured_search.global_search.community_context import GlobalCommunityContext
    from graphrag.query.structured_search.global_search.search import GlobalSearch

    if importlib.metadata.version('graphrag') != '0.3.6':
        raise ValueError('Pinned GraphRAG environment required')
    pointer = read(ROOT / 'research/completion/preflight_pointer.json')
    parent = ROOT / pointer['folder']
    documents = read(parent / 'documents.json')[:limit]
    spec = {'schema': 'graphrag-local-preflight-v1', 'parent_protocol_sha256': sha256(parent / 'protocol.json'),
            'documents_sha256': content_hash(documents), 'limit': limit, 'gleaning': 1,
            'structured_adapter': 'Native extraction prompt plus JSON schema; semantic fields converted to native tuples, model weights retained',
            'model': 'qwen3-4b-q4km', 'official_version': '0.3.6', 'historical_parameter_parity': False,
            'source_sha256': sha256(Path(__file__)),
            'local_caps': {'requests': 2000, 'input_tokens': 14_000_000, 'output_tokens': 2_000_000}}
    ident = content_hash(spec)[:24]
    folder = ROOT / 'data/reproduction_local' / ('graphrag-' + ident)
    if (folder / 'protocol.json').exists() and read(folder / 'protocol.json')['spec'] != spec:
        raise ValueError('GraphRAG configuration changed')
    if not (folder / 'protocol.json').exists():
        write_json(folder / 'protocol.json', {'id': ident, 'spec': spec, 'frozen_at': now()})
    client = LocalReproductionClient(folder / 'inference', caps=spec['local_caps'])
    schema = copy.deepcopy(ENTITY_SCHEMA)
    schema['properties']['relationships']['items']['properties']['weight'] = {'type': 'number', 'minimum': 0, 'maximum': 10}
    schema['properties']['relationships']['items']['required'].append('weight')
    phase_calls = []

    class Invoker:
        async def __call__(self, prompt, **kwargs):
            name = kwargs.get('name', 'extract')
            phase_calls.append(name)
            content = prompt.format(**kwargs.get('variables', {})) if kwargs.get('variables') else prompt
            messages = list(kwargs.get('history') or [])
            if name == 'create_community_report':
                messages += [{'role': 'user', 'content': content}]
                output = await asyncio.to_thread(client.chat, messages, schema=REPORT_SCHEMA, max_tokens=2400)
                value = json.loads(output)
                value['rating'] = float(value['rating'])
                if not kwargs['is_response_valid'](value):
                    raise ValueError('Native GraphRAG report validator rejected model output')
                return SimpleNamespace(json=value)
            content += ('\nLocal format adaptation: return the same entity and relationship facts as a JSON object with entities '
                        '(name,type,description) and relationships (source,target,keywords,description,weight). '
                        'Use at most12 entities and12 relationships, concise descriptions. Do not invent facts. '
                        'In continuation, return only missed facts, or empty arrays.')
            messages += [{'role': 'user', 'content': content}]
            output = await asyncio.to_thread(client.chat, messages, schema=schema, max_tokens=3072)
            native = tuples(json.loads(output))
            return SimpleNamespace(output=native, history=messages + [{'role': 'assistant', 'content': output}])

    report = {'id': ident, 'state': 'running', 'development_only': True, 'documents_planned': len(documents),
              'documents_complete': 0, 'paid_api_requests': 0, 'schema_adapter_deviation': spec['structured_adapter']}
    errors = []
    extractor = GraphExtractor(Invoker(), max_gleanings=1, on_error=lambda error, *_: errors.append(str(error)))
    graph = nx.Graph()
    for index, document in enumerate(documents):
        path = folder / 'documents' / (document['document_id'] + '.graphml')
        if path.exists():
            chunk_graph = nx.read_graphml(path)
        else:
            result = await extractor([document['text']], {'entity_types': ['organization', 'person', 'geo', 'event', 'concept', 'product']})
            if errors or not result.output.nodes:
                raise ValueError('GraphRAG real extraction failed: ' + str(errors))
            chunk_graph = result.output
            for _, data in chunk_graph.nodes(data=True):
                data['source_id'] = document['document_id']
            for _, _, data in chunk_graph.edges(data=True):
                data['source_id'] = document['document_id']
            path.parent.mkdir(parents=True, exist_ok=True)
            nx.write_graphml(chunk_graph, path)
        for name, data in chunk_graph.nodes(data=True):
            if name in graph:
                graph.nodes[name]['description'] += '\n' + data.get('description', '')
                graph.nodes[name]['source_id'] += ',' + document['document_id']
            else:
                graph.add_node(name, **data)
        for source, target, data in chunk_graph.edges(data=True):
            if graph.has_edge(source, target):
                graph.edges[source, target]['description'] += '\n' + data.get('description', '')
                graph.edges[source, target]['weight'] += data.get('weight', 1)
                graph.edges[source, target]['source_id'] += ',' + document['document_id']
            else:
                graph.add_edge(source, target, **data)
        report.update(documents_complete=index + 1, entities=len(graph), relations=graph.number_of_edges(), usage=client.stats(), checked_at=now())
        write_json(ROOT / 'research/completion/graphrag_local_status.json', report)
        print(json.dumps({'stage': 'graphrag_extraction', 'documents': index + 1, 'planned': len(documents)}), flush=True)
    nx.write_graphml(graph, folder / 'graph.graphml')
    partition = hierarchical_leiden(graph, max_cluster_size=10, random_seed=20261106)
    clusters = {}
    for name, cluster in partition.final_level_hierarchical_clustering().items():
        clusters.setdefault(cluster, []).append(name)
    if not clusters:
        raise ValueError('No real graph communities')
    write_json(folder / 'communities.json', clusters)
    reports = []
    encoder = tiktoken.get_encoding('cl100k_base')
    for cluster, members in sorted(clusters.items()):
        path = folder / 'reports' / (str(cluster) + '.json')
        if path.exists():
            generated = read(path)
        else:
            nodes = [{'name': name, **graph.nodes[name]} for name in members]
            edges = [{'source': a, 'target': b, **data} for a, b, data in graph.subgraph(members).edges(data=True)]
            payload = json.dumps({'entities': nodes, 'relationships': edges}, ensure_ascii=False)
            payload = encoder.decode(encoder.encode(payload, disallowed_special=())[:3500])
            value = await CommunityReportsExtractor(Invoker(), max_report_length=2400)({'input_text': payload})
            if not value.structured_output.get('findings'):
                raise ValueError('Real community report generation failed')
            generated = {'structured': value.structured_output, 'text': value.output}
            write_json(path, generated)
        values = generated['structured']
        reports.append(CommunityReport(id=str(cluster), short_id=str(cluster), community_id=str(cluster),
                                       title=values['title'], summary=values['summary'], full_content=generated['text'], rank=values['rating']))

    class LLM(BaseLLM):
        def generate(self, *args, **kwargs):
            raise NotImplementedError('Only async local inference is used')

        def stream_generate(self, *args, **kwargs):
            raise NotImplementedError('Streaming disabled')

        async def agenerate(self, messages, **kwargs):
            schema = MAP_SCHEMA if kwargs.get('response_format') else None
            phase_calls.append('map' if schema else 'reduce')
            return await asyncio.to_thread(client.chat, messages, schema=schema, max_tokens=1024)

        async def astream_generate(self, *args, **kwargs):
            if False:
                yield ''
            raise NotImplementedError('Streaming disabled')

    context = GlobalCommunityContext(reports, token_encoder=encoder)
    search = GlobalSearch(llm=LLM(), context_builder=context, token_encoder=encoder, concurrent_coroutines=1,
                          context_builder_params={'include_community_weight': False, 'shuffle_data': False, 'max_tokens': 3500})
    for question in read(parent / 'questions.json')[:2]:
        path = folder / 'queries' / (question['id'] + '.json')
        if not path.exists():
            result = await search.asearch(question['question'])
            write_json(path, {'question': question['question'], 'answer': result.response,
                              'llm_calls': result.llm_calls, 'context': {key: value.to_dict('records') for key, value in result.context_data.items()},
                              'completion_time': result.completion_time})
    report.update(state='complete', communities=len(reports), queries=2, phase_calls=phase_calls,
                  usage=client.stats(), errors=errors, checked_at=now(), full_paper_reproduction=False)
    write_json(folder / 'summary.json', report)
    write_json(ROOT / 'research/completion/graphrag_local_status.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.limit <= 200:
        parser.error('Development scope is 1 to200 original paragraphs')
    print(json.dumps(asyncio.run(run(args.limit)), ensure_ascii=False))


if __name__ == '__main__':
    main()
