"""Official GraphRAG stages over full, frozen, cross-question public corpora.

Run in the pinned GraphRAG0.3.6 environment. No graph from another method is
reused. The JSON extraction adaptation is the one exercised in the real pilot.
"""

import argparse
import asyncio
import copy
import importlib.metadata
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import tiktoken

from research.graphrag_local_run import MAP_SCHEMA, REPORT_SCHEMA, tuples
from research.local_reproduction_client import ENTITY_SCHEMA, LocalReproductionClient
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json

ROOT = Path(__file__).resolve().parents[1]
CODE = ('research/graphrag_public.py', 'research/graphrag_local_run.py', 'research/local_reproduction_client.py',
        'research/reproduction_io.py', 'research/paper_protocol.py', 'research/public_benchmark.py')
CORE = ('index/graph/extractors/graph/graph_extractor.py',
        'index/graph/extractors/summarize/description_summary_extractor.py',
        'index/graph/extractors/community_reports/community_reports_extractor.py',
        'index/verbs/graph/merge/merge_graphs.py', 'index/workflows/v1/create_base_extracted_entities.py',
        'query/structured_search/global_search/community_context.py', 'query/structured_search/global_search/search.py')


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def source_rows(domain):
    pointer = read(ROOT / 'research/completion/full_corpus_pointer.json')
    folder = ROOT / pointer['folder']
    manifest = read(folder / 'manifest.json')
    if sha256(folder / 'manifest.json') != pointer['manifest_sha256'] or sha256(folder / 'chunks.sqlite') != manifest['chunks_sqlite_sha256']:
        raise ValueError('Frozen shared corpus changed')
    with closing(sqlite3.connect((folder / 'chunks.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(row) for row in db.execute('SELECT chunks.*,documents.domain FROM chunks JOIN documents ON chunks.document_id=documents.id WHERE domain=? ORDER BY documents.id,start_token', (domain,))]
    return pointer, rows


def prepare(domain):
    import graphrag
    if importlib.metadata.version('graphrag') != '0.3.6':
        raise ValueError('Use the isolated GraphRAG0.3.6 environment')
    if not read(ROOT / 'research/completion/local_preflight_validation.json').get('local_execution_ready'):
        raise ValueError('Complete actual local baselines before full corpus processing')
    pointer, rows = source_rows(domain)
    package = Path(graphrag.__file__).parent
    core = {}
    for name in CORE:
        installed, reference = package / name, ROOT / 'research/sources/GraphRAG-v0.3.6/graphrag' / name
        if installed.read_text('utf-8-sig').replace('\r\n', '\n') != reference.read_text('utf-8-sig').replace('\r\n', '\n'):
            raise ValueError('Official GraphRAG implementation differs: ' + name)
        core[name] = {'installed_sha256': sha256(installed), 'reference_sha256': sha256(reference), 'normalized_equal': True}
    caps = {'requests': len(rows) * 30 + 2000, 'input_tokens': len(rows) * 40_000 + 8192,
            'output_tokens': len(rows) * 8000 + 3072}
    spec = {'schema': 'full-public-graphrag-v1', 'domain': domain, 'corpus_id': pointer['id'],
            'corpus_manifest_sha256': pointer['manifest_sha256'], 'source_chunks_sha256': content_hash(rows),
            'chunks': len(rows), 'code_sha256': {name: sha256(ROOT / name) for name in CODE}, 'official_core': core,
            'official_version': '0.3.6', 'model': read(ROOT / 'data/local_runtime/runtime_spec.json')['model'],
            'caps': caps, 'gleaning': 1, 'entity_record_schema': ENTITY_SCHEMA,
            'local_format_adapter': 'Native graph-extraction prompt plus JSON schema, model-generated records converted to native tuples',
            'entity_types': ['organization', 'person', 'geo', 'event', 'concept', 'product'],
            'merge': 'native merge_nodes/merge_edges and original workflow operations',
            'summary': 'native SummarizeExtractor; input4000/output500; exact duplicate descriptions removed as upstream',
            'clustering': {'method': 'native hierarchical_leiden final level', 'max_cluster_size': 10, 'seed': 20261106},
            'community_context': 'whole JSON rows, entity/relation budgets1500/1700, total3500; membership and all original sources stored separately',
            'community_report_max_output_tokens': 2400, 'report_schema': REPORT_SCHEMA,
            'query': 'native GlobalSearch, unshuffled community context3500, serial Map/Reduce, no general knowledge',
            'query_reduce_context_tokens': 3500,
            'historical_parameter_parity': False, 'paid_api_requests_cap': 0}
    ident = content_hash(spec)[:24]
    folder = ROOT / 'data/reproduction_local/graphrag_public' / ident
    if (folder / 'protocol.json').exists():
        if read(folder / 'protocol.json')['spec'] != spec:
            raise ValueError('Full GraphRAG protocol changed')
    else:
        write_json(folder / 'protocol.json', {'id': ident, 'spec': spec, 'frozen_at': now()})
        write_json(folder / 'sources.json', rows)
        for name in CODE:
            target = folder / 'source_original' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / name).read_bytes())
    write_json(ROOT / 'research/completion' / ('graphrag_public_' + domain + '_pointer.json'), {'id': ident, 'folder': folder.relative_to(ROOT).as_posix()})
    return folder, spec, rows


class Invoker:
    def __init__(self, client):
        self.client = client
        self.schema = copy.deepcopy(ENTITY_SCHEMA)
        self.schema['properties']['relationships']['items']['properties']['weight'] = {'type': 'number', 'minimum': 0, 'maximum': 10}
        self.schema['properties']['relationships']['items']['required'].append('weight')

    async def __call__(self, prompt, **kwargs):
        content = prompt.format(**kwargs['variables']) if kwargs.get('variables') else prompt
        messages = list(kwargs.get('history') or []) + [{'role': 'user', 'content': content}]
        name = kwargs.get('name', 'extract')
        if name == 'summarize':
            output = await asyncio.to_thread(self.client.chat, messages, max_tokens=500)
            return SimpleNamespace(output=output)
        if name == 'create_community_report':
            output = await asyncio.to_thread(self.client.chat, messages, schema=REPORT_SCHEMA, max_tokens=2400)
            value = json.loads(output)
            value['rating'] = float(value['rating'])
            if not kwargs['is_response_valid'](value) or not value.get('findings'):
                raise ValueError('Native GraphRAG report validation failed')
            return SimpleNamespace(json=value)
        messages[-1]['content'] += ('\nLocal format adaptation: return the same entity and relationship facts as a JSON object with entities '
                                   '(name,type,description) and relationships (source,target,keywords,description,weight). '
                                   'Use at most12 entities and12 relationships, concise descriptions. Do not invent facts. '
                                   'In continuation, return only missed facts, or empty arrays.')
        output = await asyncio.to_thread(self.client.chat, messages, schema=self.schema, max_tokens=3072)
        return SimpleNamespace(output=tuples(json.loads(output)), history=messages + [{'role': 'assistant', 'content': output}])


def community_context(graph, members, encoder):
    """Whole-record packing; never cut a JSON string or silently lose provenance."""
    nodes, edges = [], []
    for name in sorted(members, key=lambda n: (-graph.degree(n), n)):
        value = {'id': name, 'entity': name, 'description': graph.nodes[name].get('description', '')}
        if len(encoder.encode(json.dumps(nodes + [value]), disallowed_special=())) <= 1500:
            nodes.append(value)
    edge_rows = sorted(graph.subgraph(members).edges(data=True), key=lambda r: (-float(r[2].get('weight', 0)), r[0], r[1]))
    for source, target, data in edge_rows:
        value = {'id': content_hash([source, target])[:16], 'source': source, 'target': target,
                 'description': data.get('description', ''), 'weight': data.get('weight', 0)}
        if len(encoder.encode(json.dumps(edges + [value]), disallowed_special=())) <= 1700:
            edges.append(value)
    if not nodes:
        raise ValueError('No whole entity fits the frozen community-context budget')
    payload = {'Entities': nodes, 'Relationships': edges}
    if len(encoder.encode(json.dumps(payload), disallowed_special=())) > 3500:
        raise ValueError('Community context exceeds the frozen local envelope')
    return payload


def publish(folder, spec, rows, client, phase):
    reports = len(list((folder / 'reports').glob('*.json')))
    extracted = len(list((folder / 'extracted').glob('*.graphml')))
    communities = read(folder / 'communities.json') if (folder / 'communities.json').exists() else {}
    report = {'id': folder.name, 'domain': spec['domain'], 'phase': phase, 'source_chunks': len(rows),
              'extracted_chunks': extracted, 'description_summaries': len(list((folder / 'summaries').glob('*.json'))),
              'communities': len(communities), 'community_reports': reports,
              'complete': (folder / 'index_quality.json').exists(), 'usage': client.stats(),
              'paid_api_requests': 0, 'checked_at': now()}
    write_json(folder / 'summary.json', report)
    write_json(ROOT / 'research/completion' / ('graphrag_public_' + spec['domain'] + '.json'), report)
    return report


async def advance(domain, limit):
    from graphrag.index.graph.extractors.graph.graph_extractor import GraphExtractor
    from graphrag.index.graph.extractors.summarize import SummarizeExtractor
    from graphrag.index.graph.extractors.community_reports.community_reports_extractor import CommunityReportsExtractor
    from graphrag.index.verbs.graph.merge.merge_graphs import merge_nodes, merge_edges, _get_detailed_attribute_merge_operation
    from graphrag.index.workflows.v1.create_base_extracted_entities import build_steps
    from graspologic.partition import hierarchical_leiden

    folder, spec, rows = prepare(domain)
    client = LocalReproductionClient(folder / 'inference', caps=spec['caps'])
    invoke = Invoker(client)
    remaining = limit
    errors = []
    extractor = GraphExtractor(invoke, max_gleanings=1, on_error=lambda error, *_: errors.append(str(error)))
    for source in rows:
        path = folder / 'extracted' / (source['id'] + '.graphml')
        if path.exists():
            continue
        result = await extractor([source['content']], {'entity_types': spec['entity_types']})
        if errors or result.source_docs.get(0) != source['content']:
            raise ValueError('GraphRAG source extraction failed: ' + str(errors))
        for _, data in result.output.nodes(data=True):
            data['source_id'] = source['id']
        for _, _, data in result.output.edges(data=True):
            data['source_id'] = source['id']
        path.parent.mkdir(parents=True, exist_ok=True)
        nx.write_graphml(result.output, path)
        publish(folder, spec, rows, client, 'extracting')
        remaining -= 1
        print(json.dumps({'phase': 'extract', 'domain': domain, 'chunk_id': source['id'], 'nodes': len(result.output)}), flush=True)
        if remaining == 0:
            return publish(folder, spec, rows, client, 'bounded_extraction')
    merged = folder / 'graph.merged.graphml'
    if not merged.exists():
        operations = next(step['args'] for step in build_steps({}) if step['verb'] == 'merge_graphs')
        node_ops = {k: _get_detailed_attribute_merge_operation(v) for k, v in operations['nodes'].items()}
        edge_ops = {k: _get_detailed_attribute_merge_operation(v) for k, v in operations['edges'].items()}
        graph = nx.Graph()
        for source in rows:
            chunk_graph = nx.read_graphml(folder / 'extracted' / (source['id'] + '.graphml'))
            merge_nodes(graph, chunk_graph, node_ops)
            merge_edges(graph, chunk_graph, edge_ops)
        nx.write_graphml(graph, merged)
    graph = nx.read_graphml(merged)
    summary = SummarizeExtractor(invoke, max_input_tokens=4000, max_summary_length=500)
    items = [(name, graph.nodes[name]) for name in sorted(graph)] + [(tuple(sorted((a, b))), data) for a, b, data in sorted(graph.edges(data=True))]
    for name, data in items:
        path = folder / 'summaries' / (content_hash(name) + '.json')
        descriptions = sorted(set(data.get('description', '').split('\n')))
        if path.exists():
            data['description'] = read(path)['description']
            continue
        value = await summary(name, descriptions)
        write_json(path, {'item': name, 'description': value.description})
        data['description'] = value.description
        if len(descriptions) > 1:
            remaining -= 1
            publish(folder, spec, rows, client, 'summarizing_descriptions')
            if remaining == 0:
                return publish(folder, spec, rows, client, 'bounded_summaries')
    summarized = folder / 'graph.summarized.graphml'
    if not summarized.exists():
        nx.write_graphml(graph, summarized)
    if not (folder / 'communities.json').exists():
        partition = hierarchical_leiden(graph, max_cluster_size=10, random_seed=20261106)
        communities = {}
        for name, cluster in partition.final_level_hierarchical_clustering().items():
            communities.setdefault(str(cluster), []).append(name)
        write_json(folder / 'communities.json', {k: sorted(v) for k, v in communities.items()})
    encoder = tiktoken.get_encoding('cl100k_base')
    communities = read(folder / 'communities.json')
    for cluster, members in sorted(communities.items(), key=lambda p: int(p[0])):
        path = folder / 'reports' / (cluster + '.json')
        if path.exists():
            continue
        context = community_context(graph, members, encoder)
        result = await CommunityReportsExtractor(invoke, max_report_length=2400)({'input_text': json.dumps(context)})
        if not result.structured_output.get('findings'):
            raise ValueError('Missing actual community findings')
        source_ids = sorted({key.strip() for name in members for key in graph.nodes[name].get('source_id', '').split(',') if key.strip()})
        write_json(path, {'id': cluster, 'members': members, 'source_chunk_ids': source_ids, 'input': context,
                          'structured': result.structured_output, 'text': result.output})
        remaining -= 1
        publish(folder, spec, rows, client, 'community_reports')
        if remaining == 0:
            return publish(folder, spec, rows, client, 'bounded_reports')
    known = {row['id'] for row in rows}
    for _, data in items:
        if any(key.strip() not in known for key in data.get('source_id', '').split(',')):
            raise ValueError('Unknown GraphRAG original source')
    write_json(folder / 'index_quality.json', {'entities': len(graph), 'relations': graph.number_of_edges(),
               'isolated': len(list(nx.isolates(graph))), 'extracted_chunks': len(rows), 'unknown_sources': 0,
               'communities': len(communities), 'graph_sha256': sha256(summarized),
               'report_sha256': {p.name: sha256(p) for p in sorted((folder / 'reports').glob('*.json'))}, 'checked_at': now()})
    return publish(folder, spec, rows, client, 'complete')


async def native_query(folder, question, client, output_tokens=1024):
    """Use official global Map/Reduce and expose every intermediate result."""
    folder = Path(folder)
    if not (folder / 'index_quality.json').exists():
        raise ValueError('The full shared GraphRAG index is not complete')
    quality = read(folder / 'index_quality.json')
    if sha256(folder / 'graph.summarized.graphml') != quality['graph_sha256'] or any(
            sha256(folder / 'reports' / name) != expected for name, expected in quality['report_sha256'].items()):
        raise ValueError('Frozen community graph or reports changed')
    from graphrag.model import CommunityReport
    from graphrag.query.llm.base import BaseLLM
    from graphrag.query.structured_search.global_search.community_context import GlobalCommunityContext
    from graphrag.query.structured_search.global_search.search import GlobalSearch
    reports, provenance = [], {}
    for path in sorted((folder / 'reports').glob('*.json')):
        row = read(path)
        value = row['structured']
        reports.append(CommunityReport(id=row['id'], short_id=row['id'], community_id=row['id'],
                                      title=value['title'], summary=value['summary'], full_content=row['text'], rank=float(value['rating'])))
        provenance[row['id']] = row['source_chunk_ids']
    phases, errors = [], []

    class LLM(BaseLLM):
        def generate(self, *args, **kwargs):
            raise NotImplementedError('Use serial local async inference')

        def stream_generate(self, *args, **kwargs):
            raise NotImplementedError('Streaming disabled')

        async def agenerate(self, messages, **kwargs):
            schema = MAP_SCHEMA if kwargs.get('response_format') else None
            phases.append('map' if schema else 'reduce')
            try:
                return await asyncio.to_thread(client.chat, messages, schema=schema, max_tokens=1024 if schema else output_tokens)
            except Exception as error:
                errors.append(type(error).__name__ + ': ' + str(error))
                raise

        async def astream_generate(self, *args, **kwargs):
            if False:
                yield ''
            raise NotImplementedError('Streaming disabled')

    encoder = tiktoken.get_encoding('cl100k_base')
    context = GlobalCommunityContext(reports, token_encoder=encoder)
    search = GlobalSearch(llm=LLM(), context_builder=context, token_encoder=encoder, concurrent_coroutines=1,
                          max_data_tokens=3500, map_llm_params={'max_tokens': 1024, 'temperature': 0},
                          reduce_llm_params={'max_tokens': output_tokens, 'temperature': 0},
                          context_builder_params={'include_community_weight': False, 'shuffle_data': False, 'max_tokens': 3500})
    result = await search.asearch(question)
    return {'status': 'failed' if errors else 'success', 'answer': result.response, 'errors': errors,
            'context': {key: value.to_dict('records') for key, value in result.context_data.items()},
            'context_text': result.context_text, 'reduce_context': result.reduce_context_text,
            'map_responses': [{'points': row.response, 'context': row.context_text, 'llm_calls': row.llm_calls} for row in result.map_responses],
            'community_original_sources': provenance, 'llm_calls': result.llm_calls, 'phases': phases,
            'completion_time': result.completion_time, 'original_source_manifest_sha256': sha256(folder / 'sources.json')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'advance'))
    parser.add_argument('--domain', choices=('mix', 'agriculture', 'cs', 'legal'), default='mix')
    parser.add_argument('--limit', type=int, default=8, help='New extraction, multi-description-summary or report components')
    args = parser.parse_args()
    if not 1 <= args.limit <= 128:
        parser.error('Use1 to128 bounded components per invocation')
    folder = prepare(args.domain)[0]
    if args.command == 'prepare':
        result = {'id': folder.name, 'prepared': True}
    else:
        with closing(sqlite3.connect(folder / 'runner_lease.sqlite', timeout=0)) as lease:
            lease.execute('BEGIN EXCLUSIVE')
            result = asyncio.run(advance(args.domain, args.limit))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
