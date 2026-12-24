import networkx as nx

from research.graph_evidence_selection import select, source_type


def test_shared_graph_bridge_uses_original_witness_and_does_not_mutate_graph():
    graph = nx.Graph()
    graph.add_node('Film A', source_id='film')
    graph.add_node('Person B', source_id='film<SEP>bio')
    graph.add_node('Unsupported Neighbor', source_id='unrelated')
    graph.add_edge('Film A', 'Person B', source_id='film', description='Person B starred in Film A')
    graph.add_edge('Film A', 'Unsupported Neighbor', source_id='film', description='Unsupported extraction')
    sources = {
        'film': {'title': 'Film A', 'text': 'Film A stars Person B.'},
        'bio': {'title': 'Person B', 'text': 'Person B is an actor who also starred in Film C.'},
        'unrelated': {'title': 'Unrelated', 'text': 'Unsupported Neighbor is unrelated.'},
    }
    before = nx.node_link_data(graph, edges='links')
    chosen, trace = select('What star of Film A was also in Film C?', sources, graph, ['film'], limit=2)
    assert chosen == ['film', 'bio']
    assert 'unrelated' not in trace['expanded_chunks']
    assert trace['source_witnesses'][0]['both_endpoints_witnessed']
    assert nx.node_link_data(graph, edges='links') == before
    assert trace['extra_generation_requests'] == 0
    _, ablated = select('What star of Film A was also in Film C?', sources, graph, ['film'], method='without_bridge', limit=2)
    assert not ablated['source_witnesses']


def test_person_subject_ambiguity_does_not_force_exact_work_title():
    sources = {
        'work': {'title': 'Example Name', 'text': 'Example Name is a documentary film.'},
        'person': {'title': 'Example Name (person)', 'text': 'Example Name was born in1800 and was a writer.'},
        'other': {'title': 'Other Person', 'text': 'Other Person was born in1900.'},
    }
    graph = nx.Graph()
    baseline = ['work', 'other']
    simple, _ = select('Who was born earlier, Example Name or Other Person?', sources, graph, baseline, method='simple_title', limit=2)
    candidate, _ = select('Who was born earlier, Example Name or Other Person?', sources, graph, baseline, limit=2)
    assert simple == ['work', 'other']
    assert set(candidate) == {'person', 'other'}


def test_type_is_subject_predicate_not_every_mentioned_work():
    assert source_type({'title': 'Someone', 'text': 'Someone is an American film actor who starred in a documentary.'}) == 'person'
    assert source_type({'title': 'Born Rich', 'text': 'Born Rich is a documentary film about wealthy people.'}) == 'film'
