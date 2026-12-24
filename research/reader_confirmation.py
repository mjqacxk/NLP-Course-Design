"""One frozen prompt candidate, prospectively confirmed on new local public QA."""

import argparse
import json
from collections import Counter

from backend.config import ROOT
from research.autonomous_dataset import fetch, select
from research.chronology_study import STRONG_SYSTEM, answer, evaluator, prior_files, read
from research.evidence_selector import normalize
from research.hotpot_model_analysis import paired
from research.hotpot_model_pilot import now, write_json
from research.local_qa_study import LocalClient, SYSTEM
from research.paper_protocol import content_hash
from research.public_benchmark import sha256

CODE = ('research/reader_confirmation.py', 'research/chronology_study.py', 'research/local_qa_study.py',
        'research/autonomous_dataset.py', 'research/local_evidence.py', 'research/evidence_selector.py',
        'research/hotpot_model_analysis.py', 'research/hotpot_qa_core.py', 'research/evidence_selection_study.py',
        'research/lexical_study.py', 'research/paper_protocol.py', 'research/public_benchmark.py')


def known_files(root):
    extra = [path for path in (root / 'data/reader_confirmations').glob('*/inputs/*/*.json') if not path.name.endswith('.metadata.json')]
    return prior_files(root) + sorted(extra)


def freeze(root):
    config = read(root / 'research/configs/reader_confirmation_v1.json')
    spec = {'config': config, 'code_sha256': {name: sha256(root / name) for name in CODE},
            'previous_sources': {path.relative_to(root).as_posix(): sha256(path) for path in known_files(root)},
            'discovery_status_sha256': sha256(root / 'research/chronology/status.json'),
            'original_system_sha256': content_hash(SYSTEM), 'candidate_system_sha256': content_hash(STRONG_SYSTEM),
            'model': read(root / 'data/local_runtime/runtime_spec.json')['model']}
    ident = content_hash(spec)[:24]
    folder = root / 'data/reader_confirmations' / ident
    protocol = {'id': ident, 'spec': spec, 'frozen_at': now(), 'paid_api_requests': 0}
    if (folder / 'protocol.json').exists():
        protocol = read(folder / 'protocol.json')
        if protocol['spec'] != spec:
            raise ValueError('Reader confirmation protocol changed')
    else:
        write_json(folder / 'protocol.json', protocol)
    write_json(root / 'research/reader_confirmation/protocol.json', protocol)
    return folder, protocol


def validate(root, folder):
    protocol = read(folder / 'protocol.json')
    if content_hash(protocol['spec'])[:24] != protocol['id']:
        raise ValueError('Reader confirmation hash mismatch')
    amendment_path = folder / 'code_amendment.json'
    amendment = read(amendment_path) if amendment_path.exists() else {}
    if amendment and (amendment.get('protocol_sha256') != sha256(folder / 'protocol.json') or amendment.get('method_or_sampling_changed') is not False):
        raise ValueError('Invalid code maintenance amendment')
    expected = {**protocol['spec']['code_sha256'], **protocol['spec']['previous_sources']}
    expected.update(amendment.get('corrected_code_sha256', {}))
    for name, checksum in expected.items():
        if sha256(root / name) != checksum:
            raise ValueError('Frozen reader confirmation input changed: ' + name)
    return protocol


def prepare(root, folder=None):
    if folder is None:
        folder, protocol = freeze(root)
    else:
        protocol = validate(root, folder)
    if (folder / 'dataset.json').exists():
        return folder, protocol
    config = protocol['spec']['config']
    titles, questions, ids = set(), set(), set()
    for name in protocol['spec']['previous_sources']:
        for entry in read(root / name)['rows']:
            row = entry['row']
            titles.update(normalize(title) for title in row['context']['title'])
            questions.add(normalize(row['question']))
            ids.add(row['id'])
    adapter = {'id': protocol['id'], 'spec': {'config': {'dataset': config['dataset'], 'sampling': {'confirmation': config['sampling']['range']}}}}
    raw = fetch(folder, adapter, 'confirmation')
    _, excluded = select(raw, count=0, blocked_titles=titles, blocked_questions=questions, blocked_ids=ids, seed=config['sampling']['seed'])
    rejected = {row['id'] for row in excluded}
    from research.evidence_selection_study import normalized
    eligible = [{**normalized(row), 'reference_answer': row['answer']} for row in raw if row['id'] not in rejected]
    count = min(config['sampling']['per_type'], *(sum(row['type'] == kind for row in eligible) for kind in ('comparison', 'bridge')))
    if count < config['sampling']['min_per_type']:
        raise ValueError('Insufficient source-disjoint confirmation cohort')
    selected = []
    for kind in ('comparison', 'bridge'):
        selected += sorted((row for row in eligible if row['type'] == kind), key=lambda row: content_hash([config['sampling']['seed'], row['id']]))[:count]
    inputs = [{key: row[key] for key in ('id', 'question', 'type', 'documents')} for row in selected]
    references = {row['id']: {key: row[key] for key in ('reference_answer', 'gold_documents', 'supporting_facts')} for row in selected}
    write_json(folder / 'questions.json', inputs)
    write_json(folder / 'references.json', references)
    write_json(folder / 'exclusions.json', excluded)
    manifest = {'id': protocol['id'], 'n': len(inputs), 'types': dict(Counter(row['type'] for row in inputs)),
                'frozen_at': now(), 'raw_rows': len(raw), 'eligible_rows': len(eligible), 'excluded_rows': len(excluded),
                'reference_origin': 'public_train_human_annotations_project_held_out',
                'files': {name: sha256(folder / name) for name in ('questions.json', 'references.json', 'exclusions.json')}}
    write_json(folder / 'dataset.json', manifest)
    write_json(root / 'research/reader_confirmation/dataset.json', manifest)
    return folder, protocol


def execute(root, folder):
    validate(root, folder)
    manifest = read(folder / 'dataset.json')
    for name, checksum in manifest['files'].items():
        if sha256(folder / name) != checksum:
            raise ValueError('Confirmation dataset changed')
    client, metric = LocalClient(folder), evaluator(root)
    references = read(folder / 'references.json')
    for question in read(folder / 'questions.json'):
        for method in ('original_reader', 'instructed_reader'):
            path = folder / 'results' / (question['id'] + '-' + method + '.json')
            if not path.exists():
                write_json(path, answer(client, question, references[question['id']], metric, method))
        summarize(root, folder)
        print(json.dumps({'confirmation_question': question['id'], 'saved': True}), flush=True)
    return summarize(root, folder)


def summarize(root, folder):
    protocol = validate(root, folder)
    questions, refs = read(folder / 'questions.json'), read(folder / 'references.json')
    rows = [read(path) for path in (folder / 'results').glob('*.json')]
    methods = {}
    for method in ('original_reader', 'instructed_reader'):
        values = [row for row in rows if row['method'] == method]
        methods[method] = {'completed': len(values), 'planned': len(questions),
                           **{key: sum(row[key] for row in values) / len(values) if values else None for key in ('answer_em', 'answer_f1', 'support_f1', 'joint_f1')},
                           'failures': sum(bool(row.get('parse_error') or row.get('execution_error')) for row in values)}
    primary = paired(rows, questions, refs, 'instructed_reader', 'original_reader', metric='answer_f1')
    receipts = [read(path) for path in (folder / 'requests').glob('*.json')]
    complete = len(rows) == len(questions) * 2
    report = {'id': protocol['id'], 'checked_at': now(), 'complete': complete, 'completed_tasks': len(rows),
              'planned_tasks': len(questions) * 2, 'methods': methods, 'primary': primary,
              'by_type': {kind: paired(rows, questions, refs, 'instructed_reader', 'original_reader', metric='answer_f1', subset=kind) for kind in ('comparison', 'bridge')},
              'local_requests': len(receipts), 'paid_api_requests': 0,
              'usage': {key: sum(row.get('response_json', {}).get('usage', {}).get(key, 0) for row in receipts) for key in ('prompt_tokens', 'completion_tokens')},
              'criterion_met': bool(complete and primary['cluster_ci95'] and primary['cluster_ci95'][0] > 0),
              'novel_algorithm_claimed': False, 'scope': protocol['spec']['config']['interpretation']}
    write_json(folder / 'summary.json', report)
    write_json(root / 'research/reader_confirmation/status.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run', 'status'))
    parser.add_argument('--id')
    args = parser.parse_args()
    if args.id and (len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id)):
        parser.error('Exact reader confirmation ID required')
    if args.command == 'prepare':
        folder, protocol = prepare(ROOT, ROOT / 'data/reader_confirmations' / args.id if args.id else None)
        report = {'id': protocol['id'], 'folder': str(folder)}
    elif args.id:
        folder = ROOT / 'data/reader_confirmations' / args.id
        if args.command == 'run':
            from research.stage5_experiments import run_lock
            with run_lock(folder):
                report = execute(ROOT, folder)
        else:
            report = summarize(ROOT, folder)
    else:
        parser.error('Exact reader confirmation ID required')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
