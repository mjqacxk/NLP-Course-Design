"""Verify a frozen comparison against its raw responses, allocation and blinded scores."""
import json
from collections import Counter
from math import comb
from pathlib import Path

from research.paired_course_comparison import request_payload, payload_hash

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def audit(folder, max_tokens=320):
    inputs = read(folder / 'inputs.json')
    blind = read(folder / 'blind.json')
    key = read(folder / 'key.json')
    reviewed = read(folder / 'review.json')['rows']
    assert len({r['id'] for r in inputs}) == len(inputs) == len(blind) == len(reviewed)
    assert len(key) == 2 * len(inputs)
    truncated, outcomes = Counter(), Counter()
    for case, pair, rating in zip(inputs, blind, reviewed, strict=True):
        assert all(pair[k] == v for k, v in case.items()) and rating['id'] == case['id']
        scores = {}
        for label in ('A', 'B'):
            arm = key[case['id'] + label]
            digest = payload_hash(request_payload(case, arm, max_tokens))
            choice = read(folder / (digest + '.json'))['choices'][0]
            assert pair[label] == choice['message']['content']
            assert len(rating[label]) == 2 and all(v in (0, 1, 2) for v in rating[label])
            scores[arm] = sum(rating[label])
            truncated[arm] += choice['finish_reason'] == 'length'
        delta = scores['aligned'] - scores['baseline']
        outcomes['wins' if delta > 0 else 'losses' if delta < 0 else 'ties'] += 1
    n = outcomes['wins'] + outcomes['losses']
    tail = min(outcomes['wins'], outcomes['losses'])
    sign_p = min(1, 2 * sum(comb(n, i) for i in range(tail + 1)) / 2**n)
    return dict(questions=len(inputs), outcomes=dict(outcomes), length_stops=dict(truncated), exact_two_sided_sign_p=sign_p)

if __name__ == '__main__':
    root = Path(__file__).parent
    pilot, repeat = [root / name for name in ('paired_course_comparison', 'course_comparison_confirmation')]
    assert {r['id'] for r in read(pilot / 'inputs.json')}.isdisjoint(r['id'] for r in read(repeat / 'inputs.json'))
    for folder in (pilot, repeat):
        print(folder.name, audit(folder))
