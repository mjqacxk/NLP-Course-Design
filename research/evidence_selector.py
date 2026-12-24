"""Query-linked provenance coverage and one-hop evidence selection; no model calls."""

import math
import re
import unicodedata
from collections import Counter

STOP = set('a an the is are was were be been being in on at to for of and or by with from as that this which what who when where how did does do has have had it its their his her he she they into than both between'.split())


def normalize(text):
    return ' '.join(re.sub(r'[^\w\s]', ' ', unicodedata.normalize('NFKC', text).casefold()).split())


def mentions(text, alias):
    text, alias = normalize(text), normalize(alias)
    return bool(alias and re.search(r'(?<![a-z0-9])' + re.escape(alias) + r'(?![a-z0-9])', text))


def bm25(question, documents, title_weight=1):
    def tokenize(value):
        return [t for t in re.findall(r'[a-z0-9]+', value.casefold()) if t not in STOP]
    query = set(tokenize(question))
    counts = [Counter(tokenize((row['title'] + ' ') * title_weight + row['text'])) for row in documents]
    lengths = [sum(row.values()) for row in counts]
    average = sum(lengths) / len(lengths) if lengths else 1
    frequency = Counter(term for row in counts for term in row)
    scores = {}
    for doc, terms, length in zip(documents, counts, lengths):
        score = 0
        for term in query:
            tf = terms[term]
            idf = math.log(1 + (len(documents) - frequency[term] + .5) / (frequency[term] + .5))
            score += idf * tf * 2.2 / (tf + 1.2 * (.25 + .75 * length / (average or 1)))
        scores[doc['id']] = score
    return sorted(scores, key=lambda key: (-scores[key], key)), scores


def title_groups(documents, allow_parenthetical_alias=True):
    proposed = {}
    for row in documents:
        aliases = [row['title']]
        if allow_parenthetical_alias:
            aliases.append(re.sub(r'\s*\([^()]*\)\s*$', '', row['title']))
        proposed[row['id']] = {normalize(alias) for alias in aliases if len(normalize(alias)) >= 3}
    owners = Counter(alias for values in proposed.values() for alias in values)
    return [{'id': key, 'aliases': sorted(alias for alias in values if owners[alias] == 1), 'sources': [key]}
            for key, values in proposed.items()]


def select(question, baseline, groups, *, limit, relevance=None, documents=None, bridge=False):
    """Reserve sources for query-mentioned identities, then optionally follow a title link.

    groups contain names/aliases and provenance only, never relevance labels or answers.
    Missing baseline candidates cannot be introduced without explicit relevance ranks.
    """
    if limit < 1:
        raise ValueError('Positive evidence limit required')
    ranking = list(dict.fromkeys(baseline))
    pool = list(dict.fromkeys(relevance if relevance is not None else ranking))
    positions = {key: i for i, key in enumerate(pool)}
    active = [group for group in groups if any(mentions(question, alias) for alias in group['aliases'])]
    selected, traces = [], []
    remaining = list(active)
    while remaining and len(selected) < limit:
        coverage = {key: [group for group in remaining if key in group['sources']] for key in pool if key not in selected}
        coverage = {key: value for key, value in coverage.items() if value}
        if not coverage:
            break
        best = min(coverage, key=lambda key: (-len(coverage[key]), positions[key], key))
        ids = {group['id'] for group in coverage[best]}
        selected.append(best)
        traces.append({'source': best, 'reason': 'query_identity_coverage', 'groups': sorted(ids)})
        remaining = [group for group in remaining if group['id'] not in ids]
    if bridge and len(active) == 1 and len(selected) == 1 and len(selected) < limit and documents:
        by_id = {doc['id']: doc for doc in documents}
        seed = by_id[selected[0]]
        linked = [key for key in pool if key not in selected and key in by_id
                  and len(normalize(by_id[key]['title'])) >= 3 and mentions(seed['text'], by_id[key]['title'])]
        if linked:
            selected.append(linked[0])
            traces.append({'source': linked[0], 'reason': 'one_hop_title_link', 'from': seed['id']})
    for key in ranking:
        if key not in selected and len(selected) < limit:
            selected.append(key)
    return selected, {'matched_groups': [group['id'] for group in active], 'choices': traces,
                      'uncovered_groups': [group['id'] for group in remaining], 'labels_used': False}


def hotpot_rankings(question, documents):
    plain, _ = bm25(question, documents)
    weighted, _ = bm25(question, documents, title_weight=3)
    exact, _ = select(question, weighted, title_groups(documents, False), limit=2)
    facets, _ = select(question, weighted, title_groups(documents), limit=2)
    candidate, trace = select(question, weighted, title_groups(documents), limit=2, documents=documents, bridge=True)
    return {'bm25': plain[:2], 'title_bm25': weighted[:2], 'exact_title': exact,
            'facet_only': facets, 'facet_bridge': candidate}, trace
