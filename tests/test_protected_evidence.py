import networkx as nx

from research.evidence_groups import cost
from research.protected_evidence import policies


def test_extension_keeps_every_baseline_window_and_requires_new_witnessed_original():
    sources = {
        'base': {'title': 'Orion', 'text': 'Orion routes approved data through Vega.'},
        'extra': {'title': 'Vega', 'text': 'Vega keeps approved data in Oslo.'},
        'noise': {'title': 'Other', 'text': 'Unrelated notes about software installation.'},
    }
    graph = nx.Graph()
    graph.add_node('Orion', source_id='base')
    graph.add_node('Vega', source_id='base<SEP>extra')
    graph.add_edge('Orion', 'Vega', source_id='base')
    question = 'Where does Orion store approved data?'
    result = policies(question, sources, graph, ['base'])
    prefix = result['vector']['evidence']
    augmented = result['graph_extension']
    assert augmented['evidence'][:-1] == prefix
    assert augmented['evidence'][-1]['text'] == sources['extra']['text']
    assert augmented['extension']['witness']['witness_chunk_id'] == 'base'

    no_budget = policies(question, sources, graph, ['base'], cap=cost(prefix))
    assert no_budget['graph_extension']['evidence'] == prefix
    assert no_budget['text_extension']['evidence'] == prefix

    graph.edges['Orion', 'Vega']['source_id'] = 'noise'
    no_witness = policies(question, sources, graph, ['base'])
    assert no_witness['graph_extension']['extension'] is None
