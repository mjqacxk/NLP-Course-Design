"""Credential-free official GraphRAG 0.3.6 structural probe, run in its own Python 3.12 environment."""

import asyncio
import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


async def probe():
    import tiktoken
    from graspologic.partition import hierarchical_leiden
    from graphrag.index.graph.extractors.graph.graph_extractor import GraphExtractor
    from graphrag.index.graph.extractors.community_reports.community_reports_extractor import CommunityReportsExtractor
    from graphrag.model import CommunityReport
    from graphrag.query.llm.base import BaseLLM
    from graphrag.query.structured_search.global_search.community_context import GlobalCommunityContext
    from graphrag.query.structured_search.global_search.search import GlobalSearch

    names = ['FIXTURE_A' + str(i) for i in range(4)] + ['FIXTURE_B' + str(i) for i in range(4)]
    records = [f'("entity"<|>"{name}"<|>"ORGANIZATION"<|>"Fixture organization only.")' for name in names]
    for group in (names[:4], names[4:]):
        records += [f'("relationship"<|>"{a}"<|>"{b}"<|>"Fixture association."<|>10)' for a, b in combinations(group, 2)]
    records += [f'("relationship"<|>"{names[0]}"<|>"{names[4]}"<|>"Fixture bridge."<|>0.01)']
    extraction = '##'.join(records) + '##<|COMPLETE|>'
    calls = []

    class Invoker:
        async def __call__(self, prompt, **kwargs):
            name = kwargs.get('name', 'extract')
            calls.append(name)
            if name == 'create_community_report':
                report = {'title': '[FIXTURE] Community', 'summary': '[FIXTURE] Organizations are associated.',
                          'findings': [{'summary': '[FIXTURE] Link', 'explanation': 'Fixture association.'}],
                          'rating': 5.0, 'rating_explanation': '[FIXTURE]'}
                assert kwargs['is_response_valid'](report)
                return SimpleNamespace(json=report)
            return SimpleNamespace(output='' if name.startswith('extract-continuation') else extraction, history=[])

    errors = []
    extractor = GraphExtractor(Invoker(), max_gleanings=1, on_error=lambda e, *_: errors.append(str(e)))
    result = await extractor(['[FIXTURE] Two tightly connected organization groups share one weak bridge.'], {'entity_types': ['organization']})
    graph = result.output
    assert not errors and graph.number_of_nodes() == 8 and graph.number_of_edges() == 13
    partition = hierarchical_leiden(graph, max_cluster_size=4, random_seed=42)
    assignments = partition.final_level_hierarchical_clustering()
    assert set(assignments) == set(graph.nodes())
    assert {node.strip('"') for node in assignments} == set(names)
    clusters = {}
    for node, cluster in assignments.items():
        clusters.setdefault(cluster, []).append(node)
    assert len(clusters) >= 2
    reports = []
    for cluster, members in sorted(clusters.items()):
        generated = await CommunityReportsExtractor(Invoker())({'input_text': '[FIXTURE] Members: ' + ', '.join(members)})
        assert generated.structured_output['title'] == '[FIXTURE] Community'
        reports.append(CommunityReport(id=str(cluster), short_id=str(cluster), community_id=str(cluster),
                                       title=generated.structured_output['title'], summary=generated.structured_output['summary'],
                                       full_content=generated.output, rank=5.0))

    class LLM(BaseLLM):
        def generate(self, *args, **kwargs):
            raise AssertionError('Sync path not exercised')

        def stream_generate(self, *args, **kwargs):
            raise AssertionError('Streaming path not exercised')

        async def agenerate(self, messages, **kwargs):
            phase = 'map' if kwargs.get('response_format') else 'reduce'
            calls.append(phase)
            if phase == 'map':
                return json.dumps({'points': [{'description': '[FIXTURE] Two source communities are associated. [Data: Reports (0, 1)]', 'score': 90}]})
            assert any('FIXTURE' in message['content'] for message in messages)
            return '[FIXTURE] Global summary supported by generated fixture community reports.'

        async def astream_generate(self, *args, **kwargs):
            if False:
                yield ''
            raise AssertionError('Streaming path not exercised')

    encoder = tiktoken.get_encoding('cl100k_base')
    context = GlobalCommunityContext(reports, token_encoder=encoder)
    search = GlobalSearch(llm=LLM(), context_builder=context, token_encoder=encoder, concurrent_coroutines=1,
                          context_builder_params={'include_community_weight': False, 'shuffle_data': False, 'max_tokens': 2000})
    answer = await search.asearch('[FIXTURE] What are the main associations across the communities?')
    assert answer.response.startswith('[FIXTURE]') and calls.count('map') >= 1 and calls.count('reduce') == 1
    assert answer.llm_calls == calls.count('map') + calls.count('reduce')
    assert 'reports' in answer.context_data
    return {'fixture_only': True, 'official_graph_extraction_nodes': graph.number_of_nodes(), 'official_graph_edges': graph.number_of_edges(),
            'official_leiden_communities': len(clusters), 'official_community_reports': len(reports),
            'official_global_map_calls': calls.count('map'), 'official_global_reduce_calls': calls.count('reduce'),
            'extraction_gleaning_calls': sum(name.startswith('extract-continuation') for name in calls),
            'answer': answer.response, 'errors': errors, 'model_api_requests': 0,
            'tested_scope': 'Official extraction parser, gleaning path, Leiden, community-report formatter, global context and map/reduce with fixture LLMs. No real-data model quality or indexing CLI acceptance.'}


def main():
    for key in list(os.environ):
        if 'API_KEY' in key or key.startswith('AZURE_'):
            os.environ.pop(key, None)
    blocked = []
    original = socket.socket.connect

    def local_only(sock, address):
        if sock.family in (socket.AF_INET, socket.AF_INET6) and address[0] not in {'127.0.0.1', '::1', 'localhost'}:
            blocked.append(address[0])
            raise OSError('Network disabled during structural GraphRAG probe')
        return original(sock, address)

    socket.socket.connect = local_only
    try:
        report = asyncio.run(probe())
    finally:
        socket.socket.connect = original
    assert not blocked, blocked
    report.update(checked_at=datetime.now(timezone.utc).isoformat(), python=platform.python_version(), python_executable=sys.executable,
                  packages={name: importlib.metadata.version(name) for name in ('graphrag', 'lancedb', 'numpy', 'pandas', 'graspologic')},
                  compatibility_override={'declared_lancedb': '>=0.13,<0.14', 'installed': '0.14.0', 'reason': 'No current registry releases in required 0.13.x interval; explicit isolated-environment override, not pristine historical environment.'},
                  external_connections_attempted=len(blocked), script_sha256=digest(__file__))
    target = Path.cwd() / 'research/independent_baselines/graphrag-probe.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', 'utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
