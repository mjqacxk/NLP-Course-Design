"""Add one new original passage to a fixed vector context when budget permits."""

from collections import defaultdict

from research.evidence_groups import contains, cost, node_aliases, payload, select, source_keys, windows
from research.evidence_selector import bm25

PARAMETERS = {'anchor_windows': 3, 'text_shortlist': 12, 'neighbors_per_seed': 12,
              'seed_limit': 8, 'context_tokens': 3000}
METHODS = ('vector', 'text_extension', 'graph_extension')


def graph_candidates(sources, graph, anchors, base_chunks):
    """One witnessed relation from a base window can lead to a new original chunk."""
    proposals = defaultdict(list)
    witnessed = {}
    anchors_by_chunk = defaultdict(list)
    for row in anchors:
        anchors_by_chunk[row['chunk_id']].append(row)
    seeds = {}
    for name, node in graph.nodes(data=True):
        keys = set(source_keys(node, sources))
        anchor = next((row for row in anchors if row['chunk_id'] in keys
                       and any(contains(row['text'], alias) for alias in node_aliases(name))), None)
        if anchor:
            seeds[name] = anchor
    for seed in sorted(seeds, key=lambda name: (-len(name), name))[:PARAMETERS['seed_limit']]:
        neighbors = sorted(graph.neighbors(seed), key=lambda name: (-graph.edges[seed, name].get('weight', 0), name))
        for neighbor in neighbors[:PARAMETERS['neighbors_per_seed']]:
            edge = graph.edges[seed, neighbor]
            edge_sources = source_keys(edge, sources)
            for key in edge_sources:
                if key not in base_chunks:
                    witnessed[(seed, neighbor, key)] = {
                        'path': [seed, neighbor], 'anchor_id': seeds[seed]['id'], 'witness_chunk_id': key}
                    continue
                for anchor in anchors_by_chunk.get(key, []):
                    if all(any(contains(anchor['text'], alias) for alias in node_aliases(name))
                           for name in (seed, neighbor)):
                        proof = {'path': [seed, neighbor], 'witness_id': anchor['id'], 'witness_chunk_id': key}
                        for target in source_keys(graph.nodes[neighbor], sources):
                            if target not in base_chunks:
                                proposals[target].append((neighbor, proof))
    keys = sorted(set(proposals) | {key for _, _, key in witnessed})
    edges_by_source = defaultdict(list)
    for (seed, neighbor, key), proof in witnessed.items():
        edges_by_source[key].append((seed, neighbor, proof))
    result = []
    for row in windows(sources, keys):
        key = row['chunk_id']
        for seed, neighbor, proof in edges_by_source[key]:
            if all(any(contains(row['text'], alias) for alias in node_aliases(name)) for name in (seed, neighbor)):
                result.append((row, proof))
                break
        else:
            for neighbor, proof in proposals[key]:
                if any(contains(row['text'], alias) for alias in node_aliases(neighbor)):
                    result.append((row, proof))
                    break
    return result


def policies(question, sources, graph, ranking, *, cap=3000):
    """Both expansion controls add at most one window outside the same vector shortlist."""
    base, trace = select(question, sources, graph, ranking, use_graph=False, cap=cap)
    base_chunks = set(trace['candidate_vector_chunks'])
    anchors = base[:PARAMETERS['anchor_windows']]
    linked_query = question + '\n' + '\n'.join(row['text'] for row in anchors)
    outside = [{'id': key, 'title': row['title'], 'text': row['text']} for key, row in sources.items()
               if key not in base_chunks]
    text_rank, text_scores = bm25(linked_query, outside)
    text_keys = [key for key in text_rank if text_scores[key] > 0][:PARAMETERS['text_shortlist']]
    result = {'vector': {'evidence': base, 'extension': None, 'candidate_windows': 0}}
    candidates = {'text_extension': [(row, None) for row in windows(sources, text_keys)],
                  'graph_extension': graph_candidates(sources, graph, anchors, base_chunks)
                  if anchors and outside else []}
    # A single ranking over the candidate union gives both variants the same lexical score.
    by_key = {row['key']: row for rows in candidates.values() for row, _ in rows}
    docs = [{'id': key, 'title': row['title'], 'text': row['text']} for key, row in by_key.items()]
    _, query_scores = bm25(question, docs, title_weight=1)
    _, linked_scores = bm25(linked_query, docs, title_weight=1)
    for method, rows in candidates.items():
        evidence, chosen = base, None
        ranked = sorted(rows, key=lambda item: (-query_scores[item[0]['key']], -linked_scores[item[0]['key']],
                                                item[0]['key']))
        for row, proof in ranked:
            if linked_scores[row['key']] <= 0:
                continue
            extension = {**payload([row])[0], 'id': 'S' + str(len(base) + 1)}
            # Keep the full vector prefix including citation IDs and ordering.
            trial = base + [extension]
            if cost(trial) <= cap:
                evidence = trial
                chosen = {'chunk_id': row['chunk_id'], 'start': row['start'], 'end': row['end'], 'witness': proof}
                break
        result[method] = {'evidence': evidence, 'extension': chosen, 'candidate_windows': len(rows)}
    return result
