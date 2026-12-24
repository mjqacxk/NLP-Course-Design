import asyncio

import networkx as nx
import pytest
import tiktoken

from research.graphrag_public import community_context, native_query


def test_community_context_keeps_whole_records_without_mutating_original_graph():
    graph = nx.Graph()
    graph.add_node('A', description='A source entity.', source_id='chunk-one')
    graph.add_node('B', description='Another source entity.', source_id='chunk-two')
    graph.add_edge('A', 'B', description='An actual source relation.', weight=2, source_id='chunk-one')
    before = nx.node_link_data(graph, edges='edges')
    packed = community_context(graph, ['A', 'B'], tiktoken.get_encoding('cl100k_base'))
    assert {row['entity'] for row in packed['Entities']} == {'A', 'B'}
    assert packed['Relationships'][0]['description'] == 'An actual source relation.'
    assert nx.node_link_data(graph, edges='edges') == before


def test_native_query_rejects_partial_shared_index_before_invoking_any_model(tmp_path):
    with pytest.raises(ValueError, match='full shared GraphRAG index is not complete'):
        asyncio.run(native_query(tmp_path, 'A question?', None))
