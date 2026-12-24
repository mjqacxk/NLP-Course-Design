"""Query identity disambiguation and source-pair selection without answer labels."""

import re
from collections import defaultdict
from itertools import combinations

from research.evidence_selector import bm25, mentions, normalize, hotpot_rankings
from research.local_evidence import size

METHODS = ('facet_bridge', 'exact_priority', 'contextual_pairs')
PERSON = re.compile(r'\b(who|singer|musician|author|writer|director|actor|actress|born|person|scientist|composer|politician)\b', re.I)
WORK = re.compile(r'\b(song|album|film|movie|book|novel|documentary)\b', re.I)


def aliases(documents):
    groups = defaultdict(list)
    for doc in documents:
        full = normalize(doc['title'])
        base = normalize(re.sub(r'\s*\([^()]*\)\s*$', '', doc['title']))
        for value in sorted({full, base}):
            if len(value) >= 3:
                groups[value].append(doc['id'])
    return dict(groups)


def query_groups(question, documents):
    matched = [(alias, values) for alias, values in aliases(documents).items() if mentions(question, alias)]
    # Prefer the explicit longest identity; "Alice (film)" must not activate
    # the shorter "Alice" as a second, conflicting query subject.
    result = []
    for alias, values in sorted(matched, key=lambda item: (-len(item[0]), item[0])):
        if any(mentions(longer, alias) for longer, _ in result):
            continue
        result.append((alias, values))
    return result


def disambiguate(question, documents, *, contextual):
    by_id = {doc['id']: doc for doc in documents}
    _, relevance = bm25(question, documents, title_weight=3)
    order = sorted(relevance, key=lambda key: (-relevance[key], key))
    rank = {key: index for index, key in enumerate(order)}
    selected, trace = [], []
    for alias, candidates in query_groups(question, documents):
        def utility(key):
            doc = by_id[key]
            full = normalize(doc['title'])
            exact = full == alias
            if not contextual:
                return (int(exact), -rank[key], key)
            opening = doc['sentences'][0] if doc.get('sentences') else doc['text'].split('. ')[0]
            qualifier = re.search(r'\(([^()]*)\)\s*$', doc['title'])
            qualifier = qualifier.group(1).casefold() if qualifier else ''
            incompatible = bool(PERSON.search(question) and WORK.search(qualifier))
            disambiguation = 'disambiguation' in qualifier
            _, local_scores = bm25(question, [{'id': c, 'title': by_id[c]['title'],
                                                'text': by_id[c].get('sentences', [by_id[c]['text']])[0]} for c in candidates], title_weight=1)
            # Exact titles are a useful prior, but do not override an explicit
            # type conflict (a song offered for a question asking a person).
            score = local_scores[key] + .6 * int(exact) - 3 * int(incompatible) - 4 * int(disambiguation)
            if PERSON.search(question) and PERSON.search(opening):
                score += .3
            return (score, -rank[key], key)
        winner = max(candidates, key=utility)
        selected.append(winner)
        trace.append({'alias': alias, 'candidate_ids': sorted(candidates), 'chosen_id': winner,
                      'ambiguous': len(candidates) > 1, 'contextual': contextual})
    return list(dict.fromkeys(selected)), trace, order, relevance


def select_sources(question, documents, method):
    if method not in METHODS:
        raise ValueError('Known entity-evidence method required')
    if method == 'facet_bridge':
        ranks, trace = hotpot_rankings(question, documents)
        return ranks['facet_bridge'], {'identity_resolution': [], 'original_selector': trace, 'labels_accessed': False}
    anchors, trace, ranking, scores = disambiguate(question, documents, contextual=method == 'contextual_pairs')
    if len(documents) < 2:
        return ranking, {'identity_resolution': trace, 'labels_accessed': False}
    if method == 'exact_priority':
        chosen = anchors[:2]
        if len(chosen) == 1:
            seed = next(row for row in documents if row['id'] == chosen[0])
            linked = [row['id'] for row in documents if row['id'] not in chosen and mentions(seed['text'], row['title'])]
            chosen += sorted(linked, key=ranking.index)[:1]
        chosen += [key for key in ranking if key not in chosen]
        return chosen[:2], {'identity_resolution': trace, 'labels_accessed': False}
    by_id = {row['id']: row for row in documents}
    max_score = max(scores.values(), default=1) or 1
    rank = {key: index for index, key in enumerate(ranking)}
    witnesses = {}
    def pair_score(pair):
        coverage = sum(key in pair for key in anchors)
        relevance = sum(scores[key] / max_score for key in pair)
        bridge = 0.
        for seed, target in (pair, pair[::-1]):
            if seed not in anchors:
                continue
            target_title = by_id[target]['title']
            for index, sentence in enumerate(by_id[seed].get('sentences', [by_id[seed]['text']])):
                if mentions(sentence, target_title):
                    bridge = max(bridge, 1.)
                    witnesses[(seed, target)] = {'from': seed, 'to': target, 'sentence_index': index,
                                                  'text': sentence, 'edge_origin': 'exact_original_title_mention'}
        # Hard identity coverage protects comparisons; link utility operates only
        # after coverage, preserving both named subjects before following a hop.
        return (coverage, relevance + (.8 * bridge if len(anchors) == 1 else 0), -sum(rank[key] for key in pair))
    pair = max(combinations(ranking, 2), key=pair_score)
    ordered = sorted(pair, key=lambda key: (key not in anchors, rank[key]))
    return ordered, {'identity_resolution': trace, 'selected_pair': ordered,
                     'link_witnesses': [value for key, value in witnesses.items() if set(key) == set(pair)],
                     'labels_accessed': False, 'graph_kind': 'original_text_title_links_not_LLM_KG'}


def pack(question, documents, method, token_cap=900):
    ranking, trace = select_sources(question, documents, method)
    selected = []
    for ident in ranking:
        index, document = next((i, row) for i, row in enumerate(documents) if row['id'] == ident)
        for sentence_index, text in enumerate(document['sentences']):
            if not text.strip():
                continue
            row = {'id': f'S{index}:{sentence_index}', 'document_id': ident, 'title': document['title'],
                   'sentence_index': sentence_index, 'text': text}
            if size(selected + [row]) <= token_cap:
                selected.append(row)
    return selected, {'method': method, 'tokens': size(selected), 'token_cap': token_cap,
                      'source_ids': sorted({row['document_id'] for row in selected}), 'trace': trace,
                      'labels_accessed': False, 'scope': 'per-question distractor candidate set'}
