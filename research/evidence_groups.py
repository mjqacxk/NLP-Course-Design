"""Question-linked original-text windows and atomic, source-witnessed KG groups.

Selection receives no reference answers, support labels or question-type labels.
All text in the returned model payload is an exact original character span.
"""

import json
import re
from collections import defaultdict
from functools import lru_cache

import tiktoken

from research.evidence_selector import bm25, mentions, normalize
from research.graph_evidence_selection import _node_aliases

PARAMETERS = {'neighbor_sentences': 1, 'candidate_chunks': 8, 'seed_limit': 4,
              'neighbors_per_seed': 8, 'witnesses_per_edge': 2, 'max_groups': 24,
              'overlap_threshold': .65, 'path_bonus': 1.25, 'max_windows': 10}


@lru_cache(maxsize=1)
def encoder():
    return tiktoken.get_encoding('cl100k_base')


def cost(evidence):
    return len(encoder().encode(json.dumps(evidence, ensure_ascii=False), disallowed_special=()))


@lru_cache(maxsize=4096)
def canonical(text):
    return ' ' + normalize(text) + ' '


@lru_cache(maxsize=1024)
def node_aliases(name):
    return tuple(sorted(_node_aliases(name)))


def contains(text, alias):
    return len(canonical(alias)) > 2 and canonical(alias) in canonical(text)


def windows(sources, keys):
    result = []
    for key in dict.fromkeys(keys):
        text = sources[key]['text']
        boundaries = [0] + [m.end() for m in re.finditer(r'(?<=[.!?])\s+(?=[A-Z0-9])|\n+', text)] + [len(text)]
        spans = []
        for start, end in zip(boundaries, boundaries[1:]):
            while start < end and text[start].isspace():
                start += 1
            while end > start and text[end - 1].isspace():
                end -= 1
            if end > start:
                spans.append((start, end))
        seen = set()
        for index in range(len(spans)):
            first = max(0, index - PARAMETERS['neighbor_sentences'])
            last = min(len(spans) - 1, index + PARAMETERS['neighbor_sentences'])
            start, end = spans[first][0], spans[last][1]
            if (start, end) in seen:
                continue
            seen.add((start, end))
            result.append({'key': f'{key}:{start}:{end}', 'chunk_id': key, 'start': start, 'end': end,
                           'title': sources[key].get('title', key), 'text': text[start:end]})
    return result


def overlap(left, right):
    if left['chunk_id'] != right['chunk_id']:
        return 0.
    return max(0, min(left['end'], right['end']) - max(left['start'], right['start'])) / min(
        left['end'] - left['start'], right['end'] - right['start'])


def payload(selected):
    return [{'id': 'S' + str(index + 1), 'chunk_id': row['chunk_id'], 'start': row['start'], 'end': row['end'],
             'title': row['title'], 'text': row['text']} for index, row in enumerate(selected)]


def source_keys(data, sources):
    return [key for key in data.get('source_id', '').split('<SEP>') if key in sources]


def graph_groups(question, sources, graph):
    """Build at most two-edge groups; endpoint co-occurrence is a witness, not entailment."""
    seeds = [name for name in graph if any(contains(question, alias) for alias in node_aliases(name))]
    seeds = sorted(seeds, key=lambda name: (-len(normalize(name)), name))[:PARAMETERS['seed_limit']]
    by_chunk = defaultdict(list)
    for row in windows(sources, sorted(sources)):
        by_chunk[row['chunk_id']].append(row)

    def edge_windows(a, b):
        values = []
        for key in source_keys(graph.edges[a, b], sources):
            for row in by_chunk[key]:
                if all(any(contains(row['text'], alias) for alias in node_aliases(name)) for name in (a, b)):
                    values.append(row)
        values.sort(key=lambda row: (len(row['text']), row['key']))
        return values[:PARAMETERS['witnesses_per_edge']]

    groups = []
    seen = set()
    for seed in seeds:
        neighbors = sorted(graph.neighbors(seed), key=lambda name: (not mentions(question, name), name))[
            :PARAMETERS['neighbors_per_seed']]
        for bridge in neighbors:
            first_windows = edge_windows(seed, bridge)
            # One edge can lead to a second original chunk containing facts about the bridge.
            tails = [([seed, bridge], row) for key in source_keys(graph.nodes[bridge], sources) for row in by_chunk[key]
                     if any(contains(row['text'], alias) for alias in node_aliases(bridge))]
            for target in sorted(graph.neighbors(bridge), key=lambda name: (not mentions(question, name), name))[
                    :PARAMETERS['neighbors_per_seed']]:
                if target != seed:
                    tails.extend(([seed, bridge, target], row) for row in edge_windows(bridge, target))
            for first in first_windows:
                for path, second in sorted(tails, key=lambda item: (-len(item[0]), item[1]['key'])):
                    if first['chunk_id'] == second['chunk_id']:
                        continue
                    signature = tuple(sorted((first['key'], second['key'])))
                    if signature in seen:
                        continue
                    seen.add(signature)
                    groups.append({'windows': [first, second], 'path': path,
                                   'source_chunks': [first['chunk_id'], second['chunk_id']],
                                   'witness_check': 'literal_endpoint_cooccurrence_in_edge_source'})
    return seeds, groups


def select(question, sources, graph, ranking, *, use_graph=True, cap=3000):
    """Same sentence selection for graph candidate and non-graph compression control."""
    if not question.strip() or cap < 1:
        raise ValueError('Question and positive context budget required')
    if any(not row.get('text') for row in sources.values()):
        raise ValueError('Nonempty original sources required')
    ranking = list(dict.fromkeys(key for key in ranking if key in sources))[:PARAMETERS['candidate_chunks']]
    candidates = windows(sources, ranking)
    seeds, groups = graph_groups(question, sources, graph) if use_graph else ([], [])
    lookup = {row['key']: row for row in candidates}
    for group in groups:
        for row in group['windows']:
            lookup[row['key']] = row
    ordered = list(lookup.values())
    docs = [{'id': row['key'], 'title': row['title'], 'text': row['text']} for row in ordered]
    _, relevance = bm25(question, docs, title_weight=0)
    maximum = max(relevance.values(), default=0) or 1
    positions = {key: i for i, key in enumerate(ranking)}
    scores = {row['key']: relevance[row['key']] / maximum + .15 / (1 + positions.get(row['chunk_id'], 100))
              for row in ordered}
    groups = sorted(groups, key=lambda g: (-sum(scores[w['key']] for w in g['windows']), str(g['path']),
                                          g['windows'][0]['key']))[:PARAMETERS['max_groups']]
    options = [{'windows': [row], 'path': [], 'score': scores[row['key']]} for row in candidates]
    options += [{**group, 'score': sum(scores[w['key']] for w in group['windows']) + PARAMETERS['path_bonus']}
                for group in groups]
    selected, accepted, skipped = [], [], 0
    unit_costs = {row['key']: cost(payload([row])) for row in ordered}
    while options and len(selected) < PARAMETERS['max_windows']:
        scored = []
        for index, option in enumerate(options):
            additions = [w for w in option['windows'] if not any(
                w['chunk_id'] == old['chunk_id'] and old['start'] <= w['start'] and old['end'] >= w['end'] for old in selected)]
            if not additions or any(overlap(w, old) >= PARAMETERS['overlap_threshold'] for w in additions for old in selected):
                continue
            trial = selected + additions
            if len(trial) > PARAMETERS['max_windows']:
                continue
            # A relation group's windows are accepted together, never one half of the group.
            utility = option['score'] / max(1, sum(unit_costs[w['key']] for w in additions)) ** .5
            scored.append((utility, -index, index, additions))
        if not scored:
            skipped = len(options)
            break
        _, _, index, additions = max(scored, key=lambda row: row[:2])
        option = options.pop(index)
        tokens = cost(payload(selected + additions))
        if tokens > cap:
            skipped += 1
            continue
        selected.extend(additions)
        if option['path']:
            accepted.append({'path': option['path'], 'window_keys': [w['key'] for w in option['windows']],
                             'source_chunks': option['source_chunks'], 'tokens_after': tokens})
    evidence = payload(selected)
    assert cost(evidence) <= cap
    for row in evidence:
        assert row['text'] == sources[row['chunk_id']]['text'][row['start']:row['end']]
    return evidence, {'policy': 'graph_groups' if use_graph else 'vector_windows', 'tokens': cost(evidence),
                      'cap': cap, 'seed_entities': seeds, 'candidate_groups': len(groups), 'accepted_groups': accepted,
                      'group_count': len(accepted), 'candidate_vector_chunks': ranking, 'skipped_options': skipped,
                      'selected_chunks': sorted({row['chunk_id'] for row in evidence}),
                      'graph_text_passed_to_reader': False, 'labels_used': False, 'extra_model_requests': 0}
