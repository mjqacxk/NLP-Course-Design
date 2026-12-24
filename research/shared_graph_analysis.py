"""Recompute shared-graph outcomes from original sentences and publisher labels.

This script never calls a model. Development/validation outputs cannot become
confirmatory results by changing a command-line flag.
"""

import argparse
import copy
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from statistics import NormalDist

import numpy as np

from research.evidence_selector import normalize
from research.hotpot_qa_core import official_metrics
from research.lexical_study import source_components
from research.local_qa_study import parse, score_answer
from research.local_reproduction_client import ANSWER_SCHEMA
from research.chronology_study import STRONG_SYSTEM
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json

SEED = 20261106
DRAWS = 5000
COMPARISONS = ('official', 'simple_title')
ABLATIONS = ('without_disambiguation', 'without_bridge', 'without_provenance')


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def paired(records, candidate, baseline, metric, *, draws=DRAWS):
    values = [{**row, 'difference': row['scores'][candidate][metric] - row['scores'][baseline][metric]}
              for row in records if candidate in row['scores'] and baseline in row['scores']]
    groups = source_components(values)
    differences = np.asarray([row['difference'] for row in values], dtype=float)
    result = {'candidate': candidate, 'baseline': baseline, 'metric': metric, 'n': len(values),
              'clusters': len(groups), 'largest_cluster': max(map(len, groups), default=0),
              'mean_difference': float(differences.mean()) if len(values) else None,
              'ci95': None, 'ci97_5': None, 'permutation_p_two_sided': None,
              'draws': draws, 'seed': SEED}
    if len(groups) < 2:
        return result
    sums = np.asarray([differences[group].sum() for group in groups])
    sizes = np.asarray(list(map(len, groups)))
    indices = np.random.default_rng(SEED).integers(0, len(groups), (draws, len(groups)))
    bootstrap = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
    result.update(ci95=np.quantile(bootstrap, [.025, .975]).tolist(),
                  ci97_5=np.quantile(bootstrap, [.0125, .9875]).tolist())
    signs = np.random.default_rng(SEED + 1).choice([-1, 1], size=(draws * 2, len(groups)))
    null = np.abs((signs * sums).sum(axis=1) / len(values))
    result['permutation_p_two_sided'] = float((1 + (null >= abs(differences.mean()) - 1e-12).sum()) / (1 + len(null)))
    return result


def holm(values):
    """Family correction for choosing any of the three claimed mechanisms."""
    adjusted, previous = {}, 0.
    ordered = sorted(values.items(), key=lambda row: (row[1], row[0]))
    for index, (name, p_value) in enumerate(ordered):
        previous = min(1., max(previous, (len(ordered) - index) * p_value))
        adjusted[name] = previous
    return adjusted


def planning_simulation(records, *, target=500):
    """Pre-test resource planning; final inference still uses cluster bootstrap.

    Empirical cluster resampling estimates interval width and normal-approximate
    power at prespecified effects. It is not a new model experiment or a claim
    that500 questions can establish an arbitrary small effect.
    """
    if len(records) < 200 or any(sum(row['type'] == kind for row in records) < 50 for kind in ('comparison', 'bridge')):
        return {'ready': False, 'reason': 'Need complete200-question validation with both problem types before final test access'}
    scenarios = {}
    normal = NormalDist()
    z = normal.inv_cdf(.9875)
    for baseline in COMPARISONS:
        estimate = paired(records, 'candidate', baseline, 'answer_f1')
        groups = source_components(records)
        differences = np.asarray([r['scores']['candidate']['answer_f1'] - r['scores'][baseline]['answer_f1'] for r in records])
        sums = np.asarray([differences[group].sum() for group in groups])
        sizes = np.asarray(list(map(len, groups)))
        if len(groups) < 2:
            return {'ready': False, 'reason': 'Fewer than2 independent support-source components'}
        indices = np.random.default_rng(SEED + 2).integers(0, len(groups), (DRAWS, len(groups)))
        empirical = sums[indices].sum(axis=1) / sizes[indices].sum(axis=1)
        projected_se = float(empirical.std(ddof=1) * np.sqrt(len(records) / target))
        scenarios[baseline] = {'validation_difference': estimate['mean_difference'], 'target_questions': target,
                 'estimated_se': projected_se, 'estimated_ci97_5_width': 2 * z * projected_se,
                 'approximate_mde80': (z + normal.inv_cdf(.8)) * projected_se,
                 'estimated_power': {str(effect): 1 - normal.cdf(z - effect / projected_se) if projected_se else None
                                     for effect in (.02, .03, .05, .10)}}
    return {'ready': True, 'basis': 'validation-only empirical support-source cluster resampling with sqrt-n projection; planning approximation',
            'target': target, 'scenarios': scenarios, 'does_not_guarantee_test_success': True, 'final_test_accessed': False}


def recompute(folder, *, role):
    if role not in {'development', 'validation'}:
        raise ValueError('Only exposed development/validation roles are implemented; independent confirmation needs a prospectively verified protocol')
    protocol = read(folder / 'protocol.json')
    if content_hash(protocol['spec'])[:24] != protocol['id']:
        raise ValueError('Study protocol identity changed')
    methods = protocol['spec']['methods']
    sources, questions = read(folder / 'sources.json'), read(folder / 'questions.json')
    if content_hash(sources) != protocol['spec']['sources_sha256']:
        raise ValueError('Frozen original evidence pool changed')
    if role == 'validation':
        cohort = ROOT / 'data/reproduction_local/cohorts' / protocol['spec']['cohort_id']
        if sha256(cohort / 'dataset.json') != protocol['spec']['cohort_manifest_sha256']:
            raise ValueError('Frozen validation cohort manifest changed')
        manifest = read(cohort / 'dataset.json')
        for name in ('questions.json', 'references.json'):
            if sha256(folder / name) != manifest['files'][name]:
                raise ValueError('Frozen validation question or reference bytes changed')
    elif content_hash(questions) != protocol['spec']['questions_sha256']:
        raise ValueError('Frozen development questions changed')
    references = (read(folder / 'references.json') if role == 'validation' else
                  read(ROOT / 'data/large_local_studies/6467fa8d4c61772668098782/references.json'))
    metadata = read(ROOT / 'research/hotpot_model_pilot/evaluator-source.json')
    evaluator = official_metrics(ROOT / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py', metadata['sha256'])
    by_source = {(row['title'], row['source_index']): row for row in sources.values()}
    indexed = {}
    raw_hashes = {}
    for path in sorted((folder / 'results').glob('*.json')):
        row = read(path)
        key = (row['question_id'], row['method'])
        if key in indexed or key[1] not in methods:
            raise ValueError('Duplicate or unknown method result')
        indexed[key] = row
        raw_hashes[path.name] = sha256(path)
    known_questions = {q['id'] for q in questions}
    if any(key[0] not in known_questions for key in indexed):
        raise ValueError('Result contains an unplanned question')
    records = []
    failures = Counter()
    linked_receipts = {}
    with closing(sqlite3.connect((folder / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as ledger:
        receipt_hashes = dict(ledger.execute("SELECT id,receipt_sha256 FROM requests WHERE state='success'"))
    for question in questions:
        record = {'id': question['id'], 'type': question['type'], 'domain': 'hotpotqa',
                  'gold_documents': sorted({normalize(title) for title in references[question['id']]['gold_documents']}), 'scores': {}}
        for method in methods:
            row = indexed.get((question['id'], method))
            if row is None:
                continue
            for evidence in row['evidence']:
                match = evidence['id'].split(':')
                if len(match) != 2 or not match[0].startswith('S'):
                    raise ValueError('Unrecognized original sentence identity')
                source = by_source.get((evidence['title'], int(match[0][1:])))
                index = evidence['sentence_index']
                if (not source or not 0 <= index < len(source['sentences']) or match[1] != str(index)
                        or evidence['text'] != source['sentences'][index] or evidence['document_id'] != source['origin_id']):
                    raise ValueError('Citation evidence differs from frozen original sentence')
            parsed = None if row.get('error') else parse(row['raw_answer'], row['evidence']) if row.get('parsed') else None
            if parsed is not None:
                if parsed != row['parsed']:
                    raise ValueError('Stored parsed answer differs from original model output')
                schema = copy.deepcopy(ANSWER_SCHEMA)
                if row['evidence']:
                    schema['properties']['citations']['items'] = {'type': 'string', 'enum': [item['id'] for item in row['evidence']]}
                else:
                    schema['properties']['citations']['maxItems'] = 0
                payload = {'question': question['question'], 'evidence': row['evidence'], 'graph': row['graph']}
                messages = [{'role': 'system', 'content': STRONG_SYSTEM},
                            {'role': 'user', 'content': json.dumps(payload, ensure_ascii=False)}]
                body = {'model': 'qwen3-4b-q4km', 'messages': messages, 'temperature': 0, 'seed': SEED,
                        'max_tokens': 256, 'stream': False, 'chat_template_kwargs': {'enable_thinking': False},
                        'response_format': {'type': 'json_schema', 'json_schema': {'name': 'result', 'strict': True, 'schema': schema}}}
                receipt_id = content_hash(['http://127.0.0.1:8777/v1/chat/completions', body])
                receipt_path = folder / 'inference/requests' / (receipt_id + '.json')
                if not receipt_path.exists() or sha256(receipt_path) != receipt_hashes.get(receipt_id):
                    raise ValueError('Answer lacks its verified successful raw model receipt')
                receipt = read(receipt_path)
                if receipt['response_json']['choices'][0]['message']['content'] != row['raw_answer']:
                    raise ValueError('Answer differs from raw model response')
                linked_receipts[question['id'] + '-' + method] = receipt_id
            failures[method] += parsed is None
            scores = score_answer(parsed, row['evidence'], references[question['id']], evaluator)
            gold = {tuple(pair) for pair in references[question['id']]['supporting_facts']}
            by_id = {e['id']: (e['title'], e['sentence_index']) for e in row['evidence']}
            cited = {by_id[key] for key in parsed['citations']} if parsed else set()
            scores['support_precision'] = len(cited & gold) / len(cited) if cited else 0.
            scores['provided_support_recall'] = len(set(by_id.values()) & gold) / len(gold)
            scores['complete_source_hit'] = float(set(references[question['id']]['gold_documents']) <= {e['title'] for e in row['evidence']})
            for metric in ('answer_em', 'answer_f1', 'support_f1', 'joint_f1'):
                if not np.isclose(scores[metric], row[metric], atol=1e-12):
                    raise ValueError('Recomputed official score differs: ' + path.name + ' ' + metric)
            record['scores'][method] = scores
        records.append(record)
    complete = len(indexed) == len(questions) * len(methods)
    pairs = {baseline: paired(records, 'candidate', baseline, 'answer_f1') for baseline in COMPARISONS}
    citation = {baseline: paired(records, 'candidate', baseline, 'support_f1') for baseline in COMPARISONS}
    ablation = {name: paired(records, 'candidate', name, 'answer_f1') for name in ABLATIONS}
    adjusted = holm({name: value['permutation_p_two_sided'] for name, value in ablation.items() if value['permutation_p_two_sided'] is not None})
    for name, value in ablation.items():
        value['holm_adjusted_p'] = adjusted.get(name)
    means = {}
    metrics = ('answer_em', 'answer_f1', 'support_f1', 'joint_f1', 'support_precision', 'provided_support_recall', 'complete_source_hit')
    for method in methods:
        values = [r['scores'][method] for r in records if method in r['scores']]
        means[method] = {'completed': len(values), 'planned': len(questions), 'failures': failures[method],
                         'means_completed': {key: float(np.mean([v[key] for v in values])) if values else None for key in metrics}}
    return {'study_id': folder.name, 'role': role, 'complete': complete, 'questions': len(questions), 'outcomes': len(indexed),
            'methods': means, 'primary_comparisons': pairs, 'citation_support_noninferiority': {'margin': -.02, 'pairs': citation},
            'mechanism_ablations': ablation, 'raw_result_hashes': raw_hashes, 'per_question_scores': records,
            'verified_answer_receipts': linked_receipts,
            'power_planning': planning_simulation(records) if complete and role == 'validation' else {'ready': False},
            'independent_effect_confirmed': False, 'claim_entailment_human_reviewed': False,
            'support_metric_scope': 'agreement with publisher support annotations, not exhaustive factual entailment',
            'model_requests': 0, 'checked_at': now(), 'analysis_source_sha256': sha256(Path(__file__))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('development', 'validation'))
    args = parser.parse_args()
    pointer = read(ROOT / 'research/completion' / ('development_selector_pointer.json' if args.stage == 'development' else 'validation_study_pointer.json'))
    folder = (ROOT / pointer['folder']).resolve()
    if not folder.is_relative_to((ROOT / 'data/reproduction_local').resolve()):
        raise ValueError('Study pointer escapes isolated research storage')
    result = recompute(folder, role=args.stage)
    write_json(ROOT / 'research/completion' / (args.stage + '_recomputed_analysis.json'), result)
    print(json.dumps({'study_id': result['study_id'], 'complete': result['complete'], 'outcomes': result['outcomes'],
                      'verified_answer_receipts': len(result['verified_answer_receipts']),
                      'primary_comparisons': result['primary_comparisons'], 'model_requests': 0}, ensure_ascii=False))


if __name__ == '__main__':
    main()
