"""Repeat a paired, fixed-evidence prompt pilot on a loopback teaching model."""
import hashlib
import json
import random
from pathlib import Path

import requests

OUT = Path(__file__).with_suffix('')
CASES = ('curated-constituency-vs-dependency', 'curated-zero-pronoun', 'curated-pos-vs-chunk',
         'curated-states-vs-time', 'curated-mlm-vs-nsp', 'curated-nb-train-predict')
COMMON = '仅依据以下课件回答问题，用中文简要解释，每个结论引用对应页号代号如[P1]。'
PROMPTS = {'baseline': COMMON, 'aligned': COMMON + '先辨认问题中比较的两个对象，分别解释每个对象，再概括区别。'}


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def run():
    OUT.mkdir(exist_ok=True)
    frozen = OUT / 'inputs.json'
    if not frozen.exists():
        response = requests.get('http://127.0.0.1:8768/api/course-rounds/dataset/latest', timeout=30)
        response.raise_for_status()
        bank = {r['id']: r for r in response.json()['questions']}
        save(frozen, [{'id': k, 'question': bank[k]['question'], 'pages': {
            p: s['text'][:1600] for p, s in bank[k]['sources'].items()}} for k in CASES])
    evaluate(OUT, frozen, 224)


def request_payload(case, arm, max_tokens):
    prompt = PROMPTS[arm] + '\n' + case['question'] + '\n' + '\n'.join(
        f'[{p}] {s}' for p, s in case['pages'].items())
    return dict(model='qwen25-3b-instruct-q4km', temperature=0, seed=224, max_tokens=max_tokens,
                   messages=[{'role': 'user', 'content': prompt}])


def payload_hash(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def evaluate(out, frozen, seed, *, max_tokens=320):
    cases = json.loads(frozen.read_text(encoding='utf-8'))
    rng = random.Random(seed)
    key, blind = {}, []
    for case in cases:
        arms = list(PROMPTS)
        rng.shuffle(arms)
        entry = dict(case)
        for label, arm in zip('AB', arms):
            payload = request_payload(case, arm, max_tokens)
            ident = payload_hash(payload)
            cache = out / (ident + '.json')
            if not cache.exists():
                response = requests.post('http://127.0.0.1:8780/v1/chat/completions', json=payload, timeout=240)
                response.raise_for_status()
                save(cache, response.json())
            entry[label] = json.loads(cache.read_text(encoding='utf-8'))['choices'][0]['message']['content']
            key[case['id'] + label] = arm
        blind.append(entry)
    save(out / 'blind.json', blind)
    save(out / 'key.json', key)


if __name__ == '__main__':
    run()
