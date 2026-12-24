import networkx as nx

from research.evidence_groups import cost, graph_groups, select, windows


def fixture():
    sources = {
        'a': {'title': 'First original', 'text': 'Orion uses Vega to route requests. This link requires consent.'},
        'b': {'title': 'Second original', 'text': 'Vega sends the approved requests to Lyra. Lyra returns the result.'},
        'c': {'title': 'Unrelated original', 'text': 'An unrelated service stores empty boxes.'},
    }
    graph = nx.Graph()
    graph.add_node('Orion', source_id='a')
    graph.add_node('Vega', source_id='a<SEP>b')
    graph.add_node('Lyra', source_id='b')
    graph.add_edge('Orion', 'Vega', source_id='a')
    graph.add_edge('Vega', 'Lyra', source_id='b')
    return sources, graph


def test_two_edge_group_retains_both_original_spans_and_conditions():
    sources, graph = fixture()
    _, groups = graph_groups('How does Orion reach Lyra?', sources, graph)
    group = next(g for g in groups if len(g['path']) == 3)
    assert set(group['source_chunks']) == {'a', 'b'}
    assert 'requires consent' in group['windows'][0]['text']
    for row in group['windows']:
        assert row['text'] == sources[row['chunk_id']]['text'][row['start']:row['end']]


def test_unwitnessed_graph_edge_cannot_create_a_source_group():
    sources, graph = fixture()
    graph.edges['Orion', 'Vega']['source_id'] = 'c'
    _, groups = graph_groups('What does Orion use?', sources, graph)
    assert groups == []


def test_group_is_not_half_accepted_when_only_one_window_fits():
    sources, graph = fixture()
    smallest = min(cost([{'id': 'S1', **{k: r[k] for k in ('chunk_id', 'start', 'end', 'title', 'text')}}])
                   for r in windows(sources, ['a', 'b']))
    evidence, trace = select('How does Orion reach Lyra?', sources, graph, ['a', 'b'], cap=smallest)
    assert cost(evidence) <= smallest
    assert trace['group_count'] == 0


def test_non_graph_control_uses_the_same_window_format_without_path_access():
    sources, graph = fixture()
    evidence, trace = select('How does Orion reach Lyra?', sources, graph, ['a', 'b'], use_graph=False)
    assert evidence and not trace['seed_entities'] and trace['group_count'] == 0
    assert trace['labels_used'] is False
    assert all(r['text'] == sources[r['chunk_id']]['text'][r['start']:r['end']] for r in evidence)
