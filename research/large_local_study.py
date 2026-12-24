"""Larger prespecified reader replication and entity-evidence algorithm evaluation."""

import argparse
import json
from collections import Counter

import httpx
import numpy as np

from backend.config import ROOT
from research.autonomous_dataset import fetch, select
from research.chronology_study import STRONG_SYSTEM, evaluator, read
from research.entity_evidence import pack
from research.evidence_selection_study import normalized
from research.evidence_selector import normalize
from research.hotpot_model_pilot import now, write_json
from research.large_local_client import LocalStudyClient
from research.lexical_study import source_components
from research.local_qa_study import SYSTEM, parse, score_answer
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reader_confirmation import known_files

METHODS = ('original_reader', 'strong_reader', 'exact_priority', 'contextual_pairs')
CODE = ('research/large_local_study.py', 'research/large_local_client.py', 'research/entity_evidence.py',
        'research/reader_confirmation.py', 'research/autonomous_dataset.py', 'research/chronology_study.py',
        'research/local_qa_study.py', 'research/evidence_selector.py', 'research/evidence_selection_study.py',
        'research/lexical_study.py', 'research/hotpot_qa_core.py', 'research/paper_protocol.py', 'research/public_benchmark.py')


def freeze(root):
    old = known_files(root)
    old += [path for path in (root / 'data/large_local_studies').glob('*/inputs/*/*.json') if not path.name.endswith('.metadata.json')]
    spec = {'config': read(root / 'research/configs/large_local_v1.json'),
            'code_sha256': {name: sha256(root / name) for name in CODE},
            'prior_sources': {path.relative_to(root).as_posix(): sha256(path) for path in old},
            'development_sha256': sha256(root / 'research/large_study/development.json'),
            'model': read(root / 'data/local_runtime/runtime_spec.json')['model'],
            'secondary_model': read(root / 'research/large_study/secondary_model.json'),
            'strong_prompt_sha256': content_hash(STRONG_SYSTEM), 'original_prompt_sha256': content_hash(SYSTEM),
            'evaluator_sha256': sha256(root / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py')}
    ident = content_hash(spec)[:24]
    folder = root / 'data/large_local_studies' / ident
    protocol = {'id': ident, 'spec': spec, 'frozen_at': now(), 'paid_api_requests': 0}
    if (folder / 'protocol.json').exists():
        protocol = read(folder / 'protocol.json')
        if protocol['spec'] != spec:
            raise ValueError('Large study protocol changed')
    else:
        write_json(folder / 'protocol.json', protocol)
    for name in CODE:
        target = folder / 'source_original' / name
        if not target.exists():
            import shutil
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, target)
    write_json(root / 'research/large_study/protocol.json', protocol)
    return folder, protocol


def validate(root, folder):
    protocol = read(folder / 'protocol.json')
    if content_hash(protocol['spec'])[:24] != protocol['id']:
        raise ValueError('Large study protocol identity differs')
    for name, expected in {**protocol['spec']['code_sha256'], **protocol['spec']['prior_sources']}.items():
        if sha256(root / name) != expected:
            raise ValueError('Frozen large study input changed: ' + name)
    return protocol


def prepare(root, folder=None):
    if folder is None:
        folder, protocol = freeze(root)
    else:
        protocol = validate(root, folder)
    if (folder / 'dataset.json').exists():
        verify_dataset(folder)
        return folder, protocol
    config = protocol['spec']['config']
    titles, questions, ids = set(), set(), set()
    for name in protocol['spec']['prior_sources']:
        for entry in read(root / name)['rows']:
            row = entry['row']
            titles.update(normalize(title) for title in row['context']['title'])
            questions.add(normalize(row['question']))
            ids.add(row['id'])
    adapter = {'id': protocol['id'], 'spec': {'config': {'dataset': config['dataset'], 'sampling': {'heldout': config['sampling']['range']}}}}
    raw = fetch(folder, adapter, 'heldout')
    _, excluded = select(raw, count=0, blocked_titles=titles, blocked_questions=questions, blocked_ids=ids, seed=config['sampling']['seed'])
    rejected = {row['id'] for row in excluded}
    eligible = [{**normalized(row), 'reference_answer': row['answer']} for row in raw if row['id'] not in rejected]
    count = min(config['sampling']['target_per_type'], *(sum(row['type'] == kind for row in eligible) for kind in ('comparison', 'bridge')))
    if count < config['sampling']['minimum_per_type']:
        raise ValueError('Not enough source-disjoint questions for prespecified minimum')
    selected, selected_question_text = [], set()
    for kind in ('comparison', 'bridge'):
        candidates = sorted((row for row in eligible if row['type'] == kind), key=lambda row: content_hash([config['sampling']['seed'], row['id']]))
        chosen = []
        for row in candidates:
            key = normalize(row['question'])
            if key in selected_question_text:
                excluded.append({'id': row['id'], 'reason': 'duplicate_selected_question'})
                continue
            chosen.append(row)
            selected_question_text.add(key)
            if len(chosen) == count:
                break
        if len(chosen) != count:
            raise ValueError('Insufficient unique questions after exact wording deduplication')
        selected += chosen
    questions = [{key: row[key] for key in ('id', 'question', 'type', 'documents')} for row in selected]
    refs = {row['id']: {key: row[key] for key in ('reference_answer', 'gold_documents', 'supporting_facts')} for row in selected}
    auxiliary = []
    for kind in ('comparison', 'bridge'):
        auxiliary += [row['id'] for row in sorted((row for row in selected if row['type'] == kind),
                                                  key=lambda row: content_hash(['secondary-fixed-subset', row['id']]))[:config['secondary']['per_type']]]
    diagnostics = sorted([row['id'] for row in selected], key=lambda key: content_hash(['empty-evidence-control', key]))[:config['diagnostics']['empty_questions']]
    for name, value in (('questions.json', questions), ('references.json', refs), ('exclusions.json', excluded),
                        ('secondary_ids.json', auxiliary), ('diagnostic_ids.json', diagnostics)):
        write_json(folder / name, value)
    manifest = {'id': protocol['id'], 'n': len(questions), 'types': dict(Counter(row['type'] for row in questions)),
                'frozen_at': now(), 'raw_rows': len(raw), 'eligible': len(eligible), 'excluded': len(excluded),
                'source_origin': 'HotpotQA public train, source-disjoint project heldout',
                'secondary_questions': len(auxiliary), 'diagnostic_empty_questions': len(diagnostics),
                'files': {name: sha256(folder / name) for name in ('questions.json', 'references.json', 'exclusions.json', 'secondary_ids.json', 'diagnostic_ids.json')}}
    write_json(folder / 'dataset.json', manifest)
    write_json(root / 'research/large_study/dataset.json', manifest)
    return folder, protocol


def verify_dataset(folder):
    manifest = read(folder / 'dataset.json')
    for name, expected in manifest['files'].items():
        if sha256(folder / name) != expected:
            raise ValueError('Frozen large dataset changed: ' + name)
    return manifest


def pair_stats(rows, questions, refs, candidate, baseline, metric='answer_f1', subset='all'):
    indexed = {(row['question_id'], row['method']): row for row in rows}
    planned = [q for q in questions if subset == 'all' or q['type'] == subset]
    records = [{'id': q['id'], 'domain': 'hotpotqa', 'gold_documents': refs[q['id']]['gold_documents'],
                'difference': indexed[(q['id'], candidate)][metric] - indexed[(q['id'], baseline)][metric]}
               for q in planned if (q['id'], candidate) in indexed and (q['id'], baseline) in indexed]
    groups = source_components(records)
    ci95 = ci975 = None
    if len(groups) > 1:
        sums = np.asarray([sum(records[i]['difference'] for i in group) for group in groups])
        sizes = np.asarray([len(group) for group in groups])
        draws = np.random.default_rng(20261106).integers(0, len(groups), (5000, len(groups)))
        values = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
        ci95, ci975 = np.quantile(values, [.025, .975]).tolist(), np.quantile(values, [.0125, .9875]).tolist()
    return {'candidate': candidate, 'comparator': baseline, 'metric': metric, 'subset': subset,
            'planned_pairs': len(planned), 'complete_pairs': len(records), 'clusters': len(groups),
            'mean_difference': float(np.mean([row['difference'] for row in records])) if records else None,
            'cluster_ci95': ci95, 'cluster_ci97_5': ci975, 'familywise_primary_alpha': .05,
            'wins': sum(row['difference'] > 0 for row in records), 'ties': sum(row['difference'] == 0 for row in records),
            'losses': sum(row['difference'] < 0 for row in records), 'per_question': records, 'draws': 5000, 'seed': 20261106}


def answer_one(client, question, reference, metric, method):
    selector = 'facet_bridge' if method in ('original_reader', 'strong_reader') else method
    evidence, packing = pack(question['question'], question['documents'], selector, 900)
    messages = [{'role': 'system', 'content': SYSTEM if method == 'original_reader' else STRONG_SYSTEM},
                {'role': 'user', 'content': json.dumps({'question': question['question'], 'evidence': evidence}, ensure_ascii=False)}]
    result = {'question_id': question['id'], 'type': question['type'], 'method': method, 'evidence': evidence,
              'packing': packing, 'input_sha256': content_hash(messages), 'raw_answer': '', 'parsed': None,
              'model': client.model}
    try:
        raw, receipt = client.invoke(messages)
        result.update(raw_answer=raw, receipt=str(receipt.relative_to(client.folder)), receipt_sha256=sha256(receipt))
        try:
            result['parsed'] = parse(raw, evidence)
        except (ValueError, TypeError) as exc:
            result['parse_error'] = str(exc)
    except (httpx.HTTPError, RuntimeError, ValueError) as exc:
        result['execution_error'] = type(exc).__name__ + ': ' + str(exc)
    result.update(score_answer(result['parsed'], evidence, reference, metric))
    gold = {tuple(row) for row in reference['supporting_facts']}
    provided = {(row['title'], row['sentence_index']) for row in evidence}
    result.update(support_sentence_recall=len(gold & provided) / len(gold),
                  joint_source_hit=float(set(reference['gold_documents']) <= set(packing['source_ids'])), completed_at=now())
    return result


def execute(root, folder, secondary=False):
    protocol = validate(root, folder)
    verify_dataset(folder)
    questions, refs = read(folder / 'questions.json'), read(folder / 'references.json')
    model, port, cohort = ('qwen25-3b-q4km', 8778, 'secondary') if secondary else ('qwen3-4b-q4km', 8777, 'primary')
    if secondary:
        ids = set(read(folder / 'secondary_ids.json'))
        questions = [q for q in questions if q['id'] in ids]
    props = LocalStudyClient(folder / 'checks', model, port).require()
    model_spec = protocol['spec']['secondary_model'] if secondary else protocol['spec']['model']
    weights = root / 'data/local_runtime' / ('secondary' if secondary else '') / model_spec['filename']
    if props.get('model_path') != str(weights) or sha256(weights) != model_spec['sha256']:
        raise ValueError('Actual local model weights do not match the protocol')
    write_json(folder / (cohort + '_server_props.json'), props)
    metric = evaluator(root)
    for index, question in enumerate(questions):
        client = LocalStudyClient(folder / 'inference' / cohort / question['id'], model, port)
        methods = ('original_reader', 'strong_reader') if secondary else METHODS
        ordered = sorted(methods, key=lambda method: content_hash(['balanced-method-order', question['id'], method]))
        for method in ordered:
            path = folder / cohort / 'results' / (question['id'] + '-' + method + '.json')
            if not path.exists():
                count = sum(1 for _ in (folder / 'inference').glob('**/requests/*.json'))
                if count >= protocol['spec']['config']['max_local_requests']:
                    raise RuntimeError('Persistent total local request cap reached')
                write_json(path, answer_one(client, question, refs[question['id']], metric, method))
        if index % 20 == 0 or index == len(questions) - 1:
            summarize(root, folder)
        print(json.dumps({'cohort': cohort, 'completed_questions': index + 1, 'planned_questions': len(questions)}), flush=True)
    return summarize(root, folder)


def summarize(root, folder):
    protocol = validate(root, folder)
    questions, refs = read(folder / 'questions.json'), read(folder / 'references.json')
    report = {'id': protocol['id'], 'checked_at': now(), 'paid_api_requests': 0,
              'scope': protocol['spec']['config']['interpretation'], 'novel_algorithm_claimed': False, 'cohorts': {}}
    for cohort in ('primary', 'secondary'):
        ids = set(read(folder / 'secondary_ids.json')) if cohort == 'secondary' else {q['id'] for q in questions}
        qs = [q for q in questions if q['id'] in ids]
        rows = [read(path) for path in (folder / cohort / 'results').glob('*.json')]
        methods = ('original_reader', 'strong_reader') if cohort == 'secondary' else METHODS
        scores = {}
        for method in methods:
            values = [row for row in rows if row['method'] == method]
            scores[method] = {'completed': len(values), 'planned': len(qs),
                             **{key: float(np.mean([row[key] for row in values])) if values else None
                                for key in ('answer_em', 'answer_f1', 'support_f1', 'joint_f1', 'support_sentence_recall', 'joint_source_hit')},
                             'failures': sum(bool(row.get('parse_error') or row.get('execution_error')) for row in values)}
        reader = pair_stats(rows, qs, refs, 'strong_reader', 'original_reader')
        algorithm = pair_stats(rows, qs, refs, 'contextual_pairs', 'strong_reader') if cohort == 'primary' else None
        complete = len(rows) == len(qs) * len(methods)
        comparisons = [pair_stats(rows, qs, refs, candidate, baseline, metric=metric)
                       for candidate, baseline in ([('contextual_pairs', 'strong_reader'), ('contextual_pairs', 'exact_priority')] if cohort == 'primary' else [('strong_reader', 'original_reader')])
                       for metric in ('support_f1', 'joint_f1', 'joint_source_hit')]
        report['cohorts'][cohort] = {'questions': len(qs), 'completed_tasks': len(rows), 'planned_tasks': len(qs) * len(methods),
                                     'complete': complete, 'methods': scores, 'reader_comparison': reader, 'algorithm_comparison': algorithm,
                                     'secondary_comparisons': comparisons,
                                     'reader_criterion_met': bool(complete and reader['cluster_ci97_5'] and reader['cluster_ci97_5'][0] > 0),
                                     'algorithm_criterion_met': bool(complete and algorithm and algorithm['cluster_ci97_5'] and algorithm['cluster_ci97_5'][0] > 0)}
    receipts = [read(path) for path in (folder / 'inference').glob('**/requests/*.json')]
    report['local_requests'] = len(receipts)
    report['usage'] = {key: sum(row.get('response_json', {}).get('usage', {}).get(key, 0) for row in receipts) for key in ('prompt_tokens', 'completion_tokens')}
    write_json(folder / 'summary.json', report)
    write_json(root / 'research/large_study/status.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run', 'secondary', 'status'))
    parser.add_argument('--id')
    args = parser.parse_args()
    if args.id and (len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id)):
        parser.error('Exact large study ID required')
    if args.command == 'prepare':
        folder, protocol = prepare(ROOT, ROOT / 'data/large_local_studies' / args.id if args.id else None)
        result = {'id': protocol['id'], 'folder': str(folder)}
    elif args.id:
        folder = ROOT / 'data/large_local_studies' / args.id
        if args.command == 'status':
            result = summarize(ROOT, folder)
        else:
            from research.stage5_experiments import run_lock
            with run_lock(folder):
                result = execute(ROOT, folder, args.command == 'secondary')
    else:
        parser.error('Exact large study ID required')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
