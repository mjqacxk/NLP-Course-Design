"""Execute three explicit exercise types after checking the supplied rule sources."""

import json
from collections import Counter

from research.course_bridge_validation import CASES, CONDITIONS, canonical, read
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


# These are the problem operands transcribed from the six frozen question texts.
# Answers are computed below, not used as operands or as execution rules.
OPERANDS = {
    'bpe-huffman-a': {'pairs': {'ab': 3, 'bc': 8, 'cd': 5}, 'weights': [7, 10]},
    'bpe-huffman-b': {'pairs': {'lm': 11, 'mn': 2, 'no': 4}, 'weights': [6, 10]},
    'char-onehot-a': {'sequence': 'axpz', 'segment': 'axp', 'vocabulary': 'xpza'},
    'char-onehot-b': {'sequence': 'fkqm', 'segment': 'fk', 'vocabulary': 'mkfq'},
    'bpe-bigram-a': {'pairs': {'ab': 2, 'bc': 9}, 'prefix': 'abc'},
    'bpe-bigram-b': {'pairs': {'wx': 8, 'xy': 3}, 'prefix': 'wxy'},
}


def best_pair(counts):
    if not counts or any(len(pair) != 2 or type(weight) is not int or weight <= 0 for pair, weight in counts.items()):
        raise ValueError('Each adjacent character pair must have a positive integer frequency')
    winners = [pair for pair, weight in counts.items() if weight == max(counts.values())]
    if len(winners) != 1:
        raise ValueError('The exercise must specify how to break a frequency tie')
    return winners[0]


def merge(prefix, pair):
    merged, index = [], 0
    while index < len(prefix):
        if prefix[index:index + 2] == pair:
            merged.append(pair)
            index += 2
        else:
            merged.append(prefix[index])
            index += 1
    return merged


def solve(chain, operands, expected_sources, supplied):
    """Use only verified source records. A missing rule never authorizes a final value."""
    verified = {name: supplied[name] for name in chain
                if name in supplied and content_hash(supplied[name]) == content_hash(expected_sources[name])}
    report = {'sources': verified, 'missing': [name for name in chain if name not in verified],
              'intermediate': None, 'final': ''}
    if chain[0] not in verified:
        return report
    if chain[0] == 'bpe':
        pair = best_pair(operands['pairs'])
        report['intermediate'] = {'selected_pair': pair, 'count': operands['pairs'][pair]}
    elif chain[0] == 'char':
        sequence, segment = operands['sequence'], operands['segment']
        offset = sequence.find(segment)
        if not segment or offset < 0 or sequence.find(segment, offset + 1) >= 0 or offset + len(segment) >= len(sequence):
            raise ValueError('The training segment must locate a unique next character')
        report['intermediate'] = {'next_character': sequence[offset + len(segment)]}
    else:
        raise ValueError('Unknown first rule')
    if chain[1] not in verified:
        return report
    if chain == ('bpe', 'huffman'):
        weights = [*operands['weights'], report['intermediate']['count']]
        if len(weights) < 2 or any(type(w) is not int or w <= 0 for w in weights):
            raise ValueError('Huffman exercise weights must be positive integers')
        report['final'] = str(sum(sorted(weights)[:2]))
    elif chain == ('char', 'onehot'):
        vocabulary, label = operands['vocabulary'], report['intermediate']['next_character']
        if len(set(vocabulary)) != len(vocabulary) or label not in vocabulary:
            raise ValueError('Vocabulary must be unique and contain the target')
        report['final'] = json.dumps([int(char == label) for char in vocabulary], separators=(',', ':'))
    elif chain == ('bpe', 'bigram'):
        prefix = operands['prefix']
        if pair not in prefix:
            raise ValueError('The selected BPE pair must occur in the input prefix')
        report['final'] = merge(prefix, pair)[-1]
    else:
        raise ValueError('Unknown exercise chain')
    return report


def replay():
    base = ROOT / 'research/course_bridge_validation'
    active = read(base / 'active.json')
    folder = ROOT / active['folder']
    if sha256(folder / 'results.json') != active['results_sha256']:
        raise ValueError('Frozen model outcomes differ')
    sources = read(folder / 'protocol.json')['spec']['sources']
    rows = []
    for ident, chain, question, expected in CASES:
        for condition, present in CONDITIONS.items():
            supplied = {chain[i]: sources[chain[i]] for i in present}
            result = solve(chain, OPERANDS[ident], sources, supplied)
            rows.append({'id': ident, 'condition': condition, 'question': question,
                         'operands': OPERANDS[ident], 'correct': canonical(result['final']) == canonical(expected), **result})
    summary = {condition: dict(Counter('correct' if r['correct'] else 'withheld' if not r['final'] else 'wrong'
                                        for r in rows if r['condition'] == condition)) for condition in CONDITIONS}
    path = folder / 'rule-replay.json'
    write_json(path, {'summary': summary, 'rows': rows, 'new_model_requests': 0,
                      'scope': 'explicit structured operands and frozen rule excerpts, no natural-language parsing or retrieval',
                      'model_results_sha256': active['results_sha256'], 'code_sha256': sha256(__file__), 'at': now()})
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == '__main__':
    replay()
