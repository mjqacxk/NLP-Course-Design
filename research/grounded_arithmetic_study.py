"""Local, frozen DROP difference-question study with independently held-out passages."""

import argparse
import importlib.util
import json
import re
from collections import Counter

import numpy as np
from scipy.stats import binomtest

from research.course_two_hop import MODEL, ROOT, read
from research.four_domain_mini import require_model
from research.grounded_arithmetic import OPERATIONS, execute, quantities
from research.local_reproduction_client import STRING, LocalReproductionClient, object_schema
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock

DATA = ROOT / 'data/public_benchmarks/drop/original'
REPORT = ROOT / 'research/grounded_arithmetic'
QUESTION_PATTERN = r'\b(?:how many (?:more|fewer|less)|how much (?:more|less)|difference (?:between|in)|how many years.*between)\b'
OUTPUT_CAP = 192
CAPS = {'requests': 560, 'input_tokens': 4_587_520, 'output_tokens': 107_520}
PROMPTS = {
    'direct': (
        'Answer the question using only the passage and its numbered numeric spans. '
        'Identify quantities that belong to the entities and attributes asked about. '
        'Write a brief calculation in calculation, then the final numeric answer alone in answer. '
        'Do not repeat the question. If information is insufficient, return an empty answer.'
    ),
    'program': (
        'Answer using only the passage and numbered numeric spans. Bind each operand to the correct entity, '
        'attribute and unit in the question, using its numeric span ID. Return the operation and operand IDs. '
        'select returns one quantity; sum, multiply, average, minimum and maximum aggregate quantities; '
        'subtract is first minus second; absolute_difference is their positive difference; divide is first/second; '
        'count counts selected distinct occurrences; percent_complement is 100 minus the selected sum. '
        'For more/fewer or a gap between quantities, normally select absolute_difference and exactly two IDs. '
        'Also write your final numeric answer alone in answer. Use abstain and an empty answer when necessary.'
    ),
}


def official_metric():
    spec = importlib.util.spec_from_file_location('official_drop_eval', DATA / 'drop_eval.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sample(split, count, excluded):
    original = read(DATA / f'drop_dataset_{split}.json')
    candidates = []
    pattern = re.compile(QUESTION_PATTERN, re.I)
    for ident, page in original.items():
        if len(page['passage']) > 5000:
            continue
        evidence = [{'id': 'P1', 'text': page['passage']}]
        if not 2 <= len(quantities(evidence)) <= 70:
            continue
        eligible = [q for q in page['qa_pairs'] if q['answer'].get('number') and pattern.search(q['question'])]
        if not eligible:
            continue
        chosen = min(eligible, key=lambda q: content_hash(['selection-v1', q['query_id']]))
        candidates.append({'id': chosen['query_id'], 'passage_id': ident, 'evidence': evidence,
                           'question': chosen['question'], 'answer': chosen['answer'],
                           'validated_answers': chosen.get('validated_answers', []),
                           'passage_sha256': content_hash(page['passage'])})
    candidates.sort(key=lambda row: content_hash(['cohort-v1', row['passage_id']]))
    selected = [row for row in candidates if row['passage_sha256'] not in excluded][:count]
    if len(selected) != count:
        raise ValueError('Not enough independent eligible passage contents')
    return selected, len(candidates)


def prepare():
    development, train_eligible = sample('train', 24, set())
    excluded = {row['passage_sha256'] for row in development}
    held_out, dev_eligible = sample('dev', 240, excluded)
    cohorts = {'development': development, 'confirmation': held_out[:120], 'replication': held_out[120:]}
    hashes = [row['passage_sha256'] for rows in cohorts.values() for row in rows]
    assert len(hashes) == len(set(hashes)) == 264
    spec = {
        'task': 'human-labelled DROP numeric difference questions, oracle passage, local reader optimization',
        'selection_pattern': QUESTION_PATTERN, 'one_question_per_passage': True,
        'selection_uses_model_outcomes': False,
        'independence': 'official train/dev separation, distinct passage IDs and exact passage content hashes',
        'metadata_issue': 'original wiki_url is repeated for most rows; no article-level independence claim',
        'cohorts_sha256': content_hash(cohorts), 'eligible_passages': {'train': train_eligible, 'dev': dev_eligible},
        'inputs': {name: sha256(DATA / name) for name in
                   ('drop_dataset_train.json', 'drop_dataset_dev.json', 'drop_eval.py', 'license.txt')},
        'prompts': PROMPTS, 'model': MODEL, 'output_cap': OUTPUT_CAP, 'caps': CAPS,
        'primary': 'executed program versus direct answer, official numeric exact match',
        'ablation': 'same program request model answer before execution',
        'stability_gate': 'positive paired 95% passage bootstrap lower bound in both confirmation and replication; '
                          'no prompt or algorithm changes between those cohorts',
        'code': {name: sha256(ROOT / name) for name in
                 ('research/grounded_arithmetic.py', 'research/grounded_arithmetic_study.py',
                  'research/local_reproduction_client.py')},
    }
    target = ROOT / 'data/course_design/grounded_arithmetic_studies' / content_hash(spec)[:24]
    if not (target / 'protocol.json').exists():
        write_json(target / 'protocol.json', {'id': target.name, 'spec': spec, 'frozen_at': now()})
        write_json(target / 'cohorts.json', cohorts)
    elif content_hash(read(target / 'cohorts.json')) != spec['cohorts_sha256']:
        raise ValueError('Frozen cohort changed')
    return target, cohorts


def request_inputs(case, method):
    spans = quantities(case['evidence'])
    data = {'question': case['question'], 'evidence': case['evidence'], 'numeric_spans': spans}
    messages = [{'role': 'system', 'content': PROMPTS[method]},
                {'role': 'user', 'content': json.dumps(data, ensure_ascii=False)}]
    schema = object_schema({'calculation': STRING, 'answer': STRING}) if method == 'direct' else object_schema({
        'operation': {'type': 'string', 'enum': list(OPERATIONS)},
        'operands': {'type': 'array', 'maxItems': 8, 'items': {'type': 'string', 'enum': [row['id'] for row in spans]}},
        'answer': STRING})
    return messages, schema


def measure(metric, answer, case):
    alternatives = [case['answer'], *case['validated_answers']]
    scores = [metric.get_metrics(answer, metric.answer_json_to_strings(gold)[0]) for gold in alternatives]
    return {'em': max(row[0] for row in scores), 'f1': max(row[1] for row in scores)}


def run(target, cohorts, phase):
    client = LocalReproductionClient(target / 'inference', caps=CAPS)
    metric = official_metric()
    require_model(8777, MODEL)
    for index, case in enumerate(cohorts[phase], 1):
        methods = sorted(PROMPTS, key=lambda method: content_hash([case['id'], method]))
        for method in methods:
            path = target / 'answers' / phase / case['id'] / (method + '.json')
            if path.exists():
                continue
            messages, schema = request_inputs(case, method)
            raw = client.chat(messages, schema=schema, max_tokens=OUTPUT_CAP)
            parsed = json.loads(raw)
            result = execute(parsed, case['evidence']) if method == 'program' else {'answer': parsed['answer']}
            write_json(path, {'input_sha256': content_hash(messages), 'raw': raw, 'parsed': parsed,
                             'result': result, 'model_score': measure(metric, parsed['answer'], case),
                             'result_score': measure(metric, result['answer'], case)})
        print(phase, index, '/', len(cohorts[phase]), flush=True)
    return summarize(target, cohorts, client)


def paired(baseline, candidate):
    differences = np.asarray(candidate) - np.asarray(baseline)
    gains = int((differences > 0).sum())
    losses = int((differences < 0).sum())
    rng = np.random.default_rng(20261108)
    means = differences[rng.integers(len(differences), size=(10_000, len(differences)))].mean(axis=1)
    return {'n': len(differences), 'baseline': int(sum(baseline)), 'candidate': int(sum(candidate)),
            'difference': float(differences.mean()),
            'paired_95ci': np.quantile(means, [.025, .975]).tolist(), 'gains': gains, 'losses': losses,
            'exact_p': float(binomtest(gains, gains + losses, .5).pvalue) if gains + losses else 1.0}


def summarize(target, cohorts, client):
    result = {'id': target.name, 'phases': {}, 'usage': client.stats(), 'updated_at': now()}
    for phase, cases in cohorts.items():
        direct, model, executed = [], [], []
        states = Counter()
        for case in cases:
            folder = target / 'answers' / phase / case['id']
            if not all((folder / (method + '.json')).exists() for method in PROMPTS):
                continue
            d, p = read(folder / 'direct.json'), read(folder / 'program.json')
            direct.append(d['result_score']['em'])
            model.append(p['model_score']['em'])
            executed.append(p['result_score']['em'])
            states[p['result']['state']] += 1
        if direct:
            result['phases'][phase] = {'completed': len(direct), 'planned': len(cases),
                                      'primary': paired(direct, executed), 'executor_ablation': paired(model, executed),
                                      'plan_model_vs_direct': paired(direct, model), 'states': states}
    write_json(target / 'status.json', result)
    write_json(REPORT / 'pointer.json', {'id': target.name, 'folder': target.relative_to(ROOT).as_posix()})
    write_json(REPORT / 'status.json', result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('prepare', 'development', 'confirmation', 'replication', 'status'))
    args = parser.parse_args()
    target, cohorts = prepare()
    if args.phase in {'prepare', 'status'}:
        result = summarize(target, cohorts, LocalReproductionClient(target / 'inference', caps=CAPS))
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        with run_lock(target):
            print(run(target, cohorts, args.phase))


if __name__ == '__main__':
    main()
