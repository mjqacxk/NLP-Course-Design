"""Development candidate: typed entity coverage and source-witnessed KG expansion."""

import re
from collections import defaultdict

from research.evidence_selector import bm25, mentions, normalize


def aliases(title):
    return {value for value in {normalize(title), normalize(re.sub(r'\s*\([^()]*\)\s*$', '', title))} if len(value) >= 3}


def question_anchors(question, sources):
    found = defaultdict(list)
    for ident, source in sources.items():
        for alias in aliases(source['title']):
            if mentions(question, alias):
                found[alias].append(ident)
    active = {}
    for alias in sorted(found, key=lambda value: (-len(value), value)):
        if not any(mentions(longer, alias) for longer in active):
            active[alias] = sorted(found[alias])
    return active


def expected_type(question):
    if re.search(r'\b(born|older|younger|nationality|occupation|birth)\b', question, re.I):
        return 'person'
    if re.search(r'\b(films?|movies?|documentaries|documentary|starred|directed)\b|\bstar of\b', question, re.I):
        return 'film'
    if re.search(r'\b(songs?|sung|singles?)\b', question, re.I):
        return 'song'
    if re.search(r'\b(novels?|books?)\b', question, re.I):
        return 'book'
    return None


def source_type(source):
    opening = source['text'][:220].lower()
    qualifier = re.search(r'\(([^()]*)\)\s*$', source['title'])
    qualifier = qualifier.group(1).lower() if qualifier else ''
    patterns = {'person': r'\b(?:(?:film|television|stage)\s+)?(?:actor|actress|singer|writer|politician|scientist|musician|director)\b',
                'song': r'\b(song|single|album)\b', 'book': r'\b(novel|book)\b',
                'film': r'\b(film|movie|television series|tv series|documentary)\b'}
    for kind, pattern in patterns.items():
        if re.search(pattern, qualifier):
            return kind
    if re.search(r'\(\s*(?:[a-z]+\s+)?born\s+\d|\b(?:was|is) born\s+(?:in\s+)?\d', opening):
        return 'person'
    predicate = re.split(r'\b(?:is|was|are|were)\b', opening, maxsplit=1)[-1]
    matches = [(match.start(), index, kind) for index, (kind, pattern) in enumerate(patterns.items())
               if (match := re.search(pattern, predicate))]
    return min(matches)[2] if matches else None


def _node_aliases(name):
    return aliases(name.replace('"', ''))


def select(question, sources, graph, baseline, *, method='candidate', limit=4):
    """Inputs contain only question, original sources and an actual extracted graph.

    Sources keyed by official chunk ID. No answer, support labels or question types.
    The graph remains immutable. All outputs retain known original source identity.
    """
    allowed = {'official', 'simple_title', 'candidate', 'without_disambiguation', 'without_bridge', 'without_provenance'}
    if method not in allowed or limit < 1:
        raise ValueError('Known method and positive source limit required')
    if any(not isinstance(key, str) or not row.get('title') or not row.get('text') for key, row in sources.items()):
        raise ValueError('Original source identity, title and text required')
    baseline = list(dict.fromkeys(key for key in baseline if key in sources))
    if method == 'official':
        return baseline[:limit], {'labels_accessed': False, 'graph_expansion': False, 'method': method}
    documents = [{'id': key, 'title': value['title'], 'text': value['text']} for key, value in sources.items()]
    ranking, relevance = bm25(question, documents, title_weight=2)
    rank = {key: index for index, key in enumerate(ranking)}
    maximum = max(relevance.values(), default=1) or 1
    active = question_anchors(question, sources)
    winners, decisions = [], []
    expected = expected_type(question)
    for alias, candidates in active.items():
        def identity_score(key):
            exact = normalize(sources[key]['title']) == alias
            conflict = bool(expected and source_type(sources[key]) and expected != source_type(sources[key]))
            score = 2 * int(exact) + relevance[key] / maximum
            if method not in {'simple_title', 'without_disambiguation'}:
                score -= 4 * int(conflict)
            return score, -rank[key]
        best = max(candidates, key=identity_score)
        winners.append(best)
        decisions.append({'alias': alias, 'candidate_chunks': candidates, 'selected_chunk': best,
                          'expected_type': expected, 'selected_source_type': source_type(sources[best])})
    if method == 'simple_title':
        selected = list(dict.fromkeys(winners + baseline + ranking))[:limit]
        return selected, {'method': method, 'labels_accessed': False, 'identities': decisions, 'graph_expansion': False}

    def known_sources(data):
        return [key for key in data.get('source_id', '').split('<SEP>') if key in sources]

    seeds = {name for name, data in graph.nodes(data=True)
             if set(known_sources(data)) & set(winners) and any(mentions(question, alias) for alias in _node_aliases(name))}
    expansion = defaultdict(float)
    witnesses = []
    if method != 'without_bridge':
        for seed in sorted(seeds):
            for neighbor in sorted(graph.neighbors(seed)):
                edge = graph.edges[seed, neighbor]
                for chunk_id in known_sources(edge):
                    source = sources[chunk_id]
                    supported = all(any(mentions(source['text'], alias) for alias in _node_aliases(name)) for name in (seed, neighbor))
                    if method != 'without_provenance' and not supported:
                        continue
                    witness = {'seed': seed, 'neighbor': neighbor, 'edge_source_chunk': chunk_id,
                               'both_endpoints_witnessed': supported, 'edge_description': edge.get('description', '')}
                    witnesses.append(witness)
                    # Only neighbor-owned original chunks can be proposed; a generated
                    # relation description is never substituted for a missing passage.
                    for key in known_sources(graph.nodes[neighbor]):
                        if method != 'without_provenance' and not any(mentions(sources[key]['text'], alias) for alias in _node_aliases(neighbor)):
                            continue
                        expansion[key] = max(expansion[key], 1.)
    pool = list(dict.fromkeys(winners + baseline + sorted(expansion, key=lambda key: (-relevance[key], key))))
    if not pool:
        pool = ranking[:20]
    selected = []
    while pool and len(selected) < limit:
        remaining = [key for key in winners if key not in selected]
        def utility(key):
            return (8 * int(key in remaining) + relevance[key] / maximum + .75 * expansion[key], -rank[key])
        best = max(pool, key=utility)
        selected.append(best)
        pool.remove(best)
    return selected, {'method': method, 'labels_accessed': False, 'identities': decisions,
                      'query_seed_entities': sorted(seeds), 'graph_expansion': method != 'without_bridge',
                      'source_witnesses': witnesses, 'expanded_chunks': sorted(expansion),
                      'graph_kind': 'official_extracted_LightRAG_with_original_chunk_provenance',
                      'extra_generation_requests': 0}
