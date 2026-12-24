"""Local source-grounded comparison study with a fresh, prespecified public cohort."""

import argparse
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

import httpx

from backend.config import ROOT
from research.autonomous_dataset import previous_files, prior_identities, select
from research.evidence_selector import normalize
from research.grounded_comparison import compare
from research.hotpot_model_analysis import paired
from research.hotpot_model_pilot import now, write_json
from research.hotpot_qa_core import official_metrics
from research.local_evidence import pack
from research.local_qa_study import LocalClient, SYSTEM, parse, score_answer
from research.paper_protocol import content_hash
from research.public_benchmark import sha256

STRONG_SYSTEM = SYSTEM + (' Answer the question as written. For a year question return the year, not yes/no. '
    'For who/which comparisons return only the requested name. Compare the relevant numerical dates for both subjects: '
    'born first or older means the earlier birth date; younger means the later birth date; a film made first means '
    'the earlier film year. Do not substitute a death year for a birth year, or a date about another person. '
    'Use the provided source title to resolve the subject of each sentence. Do not infer nationality from residence.')
METHODS = ('original_reader', 'instructed_reader', 'untyped_dates', 'grounded_dates')
CODE = ('research/grounded_comparison.py', 'research/chronology_study.py', 'research/local_qa_study.py',
        'research/local_evidence.py', 'research/autonomous_dataset.py', 'research/hotpot_model_analysis.py',
        'research/hotpot_qa_core.py', 'research/evidence_selector.py', 'research/paper_protocol.py', 'research/public_benchmark.py')


def prior_files(root, exclude_id=None):
    extra = [path for path in (root / 'data/chronology_studies').glob('*/inputs/*.json')
             if not path.name.endswith('.metadata.json') and path.relative_to(root / 'data/chronology_studies').parts[0] != exclude_id]
    return previous_files(root) + sorted(extra)


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def evaluator(root):
    meta = read(root / 'research/hotpot_model_pilot/evaluator-source.json')
    return official_metrics(root / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py', meta['sha256'])


def derived(base, question, reference, metric, variant, method):
    proof = compare(question['question'], base['evidence'], variant=variant)
    parsed = {'answer': proof['answer'], 'citations': proof['citations']} if proof['applied'] else base['parsed']
    result = {**base, 'method': method, 'parsed': parsed, 'model_parsed': base['parsed'], 'comparison': proof,
              'answer_origin': 'deterministic_source_comparison' if proof['applied'] else 'instructed_local_reader',
              'additional_model_requests': 0}
    result.update(score_answer(parsed, base['evidence'], reference, metric))
    return result


def answer(client, question, reference, metric, method, output=192):
    evidence, meta = pack(question['question'], question['documents'], 'facet_bridge', 900)
    messages = [{'role': 'system', 'content': SYSTEM if method == 'original_reader' else STRONG_SYSTEM},
                {'role': 'user', 'content': json.dumps({'question': question['question'], 'evidence': evidence}, ensure_ascii=False)}]
    result = {'question_id': question['id'], 'type': question['type'], 'method': method, 'evidence': evidence,
              'packing': meta, 'input_sha256': content_hash(messages), 'parsed': None, 'raw_answer': '', 'answer_origin': 'local_model'}
    try:
        output, receipt = client.invoke(messages, output_tokens=output, task_kind='chronology_qa')
        result.update(raw_answer=output, raw_receipt=receipt)
        try:
            result['parsed'] = parse(output, evidence)
        except (ValueError, TypeError) as exc:
            result['parse_error'] = str(exc)
    except (httpx.HTTPError, RuntimeError, ValueError) as exc:
        result['execution_error'] = type(exc).__name__ + ': ' + str(exc)
    result.update(score_answer(result['parsed'], evidence, reference, metric))
    result['completed_at'] = now()
    return result


def development(root=ROOT):
    folder = root / 'data/chronology_studies/development'
    parent = root / 'data/local_research/69a21e20f0e3b10924d90acd'
    client, metric = LocalClient(folder), evaluator(root)
    rows, questions, references = [], [], {}
    for phase in ('validation', 'test'):
        ids = set(read(parent / phase / 'qa_ids.json'))
        selected = [q for q in read(parent / phase / 'questions.json') if q['id'] in ids]
        refs = read(parent / phase / 'references.json')
        questions += selected
        references.update(refs)
        for question in selected:
            qid = question['id']
            path = folder / 'results' / (qid + '-instructed_reader.json')
            original = {**read(parent / phase / 'answers' / (qid + '-facet_bridge.json')), 'method': 'original_reader'}
            if path.exists():
                strong = read(path)
            else:
                strong = answer(client, question, refs[qid], metric, 'instructed_reader')
                write_json(path, strong)
            values = [original, strong, derived(strong, question, refs[qid], metric, 'typed', 'grounded_dates'),
                      derived(strong, question, refs[qid], metric, 'untyped', 'untyped_dates')]
            rows += values
            for value in values:
                write_json(folder / 'results' / (qid + '-' + value['method'] + '.json'), value)
            print(json.dumps({'development_question': qid, 'saved': True}), flush=True)
    report = analyze_rows(rows, questions, references)
    report.update(kind='post_hoc_development_on_all_previous_36', paid_api_requests=0,
                  local_requests=len(list((folder / 'requests').glob('*.json'))), independent_test=False)
    write_json(folder / 'summary.json', report)
    write_json(root / 'research/chronology/development.json', report)
    return report


def freeze(root=ROOT):
    config = read(root / 'research/configs/chronology_v1.json')
    spec = {'config': config, 'code_sha256': {name: sha256(root / name) for name in CODE},
            'prior_source_sha256': {path.relative_to(root).as_posix(): sha256(path)
                                   for path in prior_files(root)},
            'development_sha256': sha256(root / 'research/chronology/development.json'),
            'runtime_model': read(root / 'data/local_runtime/runtime_spec.json')['model'],
            'system_sha256': content_hash(SYSTEM), 'strong_system_sha256': content_hash(STRONG_SYSTEM),
            'evaluator_sha256': sha256(root / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py')}
    ident = content_hash(spec)[:24]
    folder = root / 'data/chronology_studies' / ident
    protocol = {'id': ident, 'spec': spec, 'frozen_at': now()}
    if (folder / 'protocol.json').exists():
        protocol = read(folder / 'protocol.json')
        if protocol['spec'] != spec:
            raise ValueError('Frozen chronology protocol changed')
    else:
        write_json(folder / 'protocol.json', protocol)
    write_json(root / 'research/chronology/protocol.json', protocol)
    return folder, protocol


def validate(root, folder):
    protocol = read(folder / 'protocol.json')
    if content_hash(protocol['spec'])[:24] != protocol['id']:
        raise ValueError('Chronology study hash mismatch')
    for name, expected in {**protocol['spec']['code_sha256'], **protocol['spec']['prior_source_sha256']}.items():
        if sha256(root / name) != expected:
            raise ValueError('Frozen chronology input changed: ' + name)
    return protocol


def prepare(root=ROOT, folder=None):
    if folder is None:
        folder, protocol = freeze(root)
    else:
        protocol = validate(root, folder)
    if (folder / 'dataset_manifest.json').exists():
        return folder, protocol
    config = protocol['spec']['config']
    dataset = config['dataset']
    titles, questions, ids = prior_identities(root)
    for old in prior_files(root, protocol['id']):
        if 'chronology_studies' in old.parts:
            for entry in read(old)['rows']:
                value = entry['row']
                titles.update(normalize(title) for title in value['context']['title'])
                questions.add(normalize(value['question']))
                ids.add(value['id'])
    if not (folder / 'source_access.json').exists():
        write_json(folder / 'source_access.json', {'first_access_attempt': now(), 'protocol_sha256': sha256(folder / 'protocol.json'), 'range': dataset['range']})
    raw, metadata = [], []
    for offset in range(dataset['range']['start'], dataset['range']['stop'], 100):
        length = min(100, dataset['range']['stop'] - offset)
        path = folder / 'inputs' / f'{offset}.json'
        meta_path = path.with_suffix('.metadata.json')
        url = 'https://datasets-server.huggingface.co/rows?' + urlencode({'dataset': dataset['repository'], 'config': 'distractor',
              'split': 'validation', 'offset': offset, 'length': length})
        if not path.exists():
            with httpx.Client(timeout=45) as client:
                response = client.get(url)
                response.raise_for_status()
            if response.headers.get('x-revision') != dataset['revision']:
                raise ValueError('Public data revision changed')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
            write_json(meta_path, {'url': url, 'sha256': sha256(path), 'revision': dataset['revision'], 'received_at': now()})
        meta, payload = read(meta_path), read(path)
        if (meta['sha256'] != sha256(path) or meta['url'] != url or meta['revision'] != dataset['revision'] or payload.get('partial')
                or payload['num_rows_total'] != 7405 or any(row.get('truncated_cells') for row in payload['rows'])
                or [row['row_idx'] for row in payload['rows']] != list(range(offset, offset + length))):
            raise ValueError('Incomplete or changed public chronology source')
        raw += [entry['row'] for entry in payload['rows']]
        metadata.append(meta)
        print(json.dumps({'fresh_rows_received': len(raw), 'paid_api_requests': 0}), flush=True)
    eligible, excluded = select(raw, count=0, blocked_titles=titles, blocked_questions=questions, blocked_ids=ids, seed=config['sampling']['seed'])
    # select(count=0) audits every row; independently use its explicit exclusion IDs.
    rejected = {row['id'] for row in excluded}
    from research.evidence_selection_study import normalized
    eligible = [{**normalized(row), 'reference_answer': row['answer']} for row in raw if row['id'] not in rejected]
    comparisons = sorted((row for row in eligible if row['type'] == 'comparison'), key=lambda row: content_hash([config['sampling']['seed'], row['id']]))[:config['sampling']['max_comparison']]
    if len(comparisons) < config['sampling']['min_comparison']:
        raise ValueError('Insufficient independent comparison cohort')
    bridges = sorted((row for row in eligible if row['type'] == 'bridge'), key=lambda row: content_hash([config['sampling']['seed'], row['id']]))[:len(comparisons)]
    if len(bridges) != len(comparisons):
        raise ValueError('Insufficient bridge negative controls')
    selected = comparisons + bridges
    references = {row['id']: {key: row[key] for key in ('reference_answer', 'supporting_facts', 'gold_documents')} for row in selected}
    inputs = [{key: row[key] for key in ('id', 'question', 'type', 'documents')} for row in selected]
    write_json(folder / 'questions.json', inputs)
    write_json(folder / 'references.json', references)
    write_json(folder / 'exclusions.json', excluded)
    manifest = {'id': protocol['id'], 'frozen_at': now(), 'n': len(inputs), 'types': dict(Counter(row['type'] for row in inputs)),
                'eligible': len(eligible), 'excluded': len(excluded), 'all_raw_rows_exposed': len(raw), 'sources': metadata,
                'reference_origin': 'publisher_human_annotation', 'files': {name: sha256(folder / name) for name in ('questions.json', 'references.json', 'exclusions.json')}}
    write_json(folder / 'dataset_manifest.json', manifest)
    write_json(root / 'research/chronology/dataset.json', manifest)
    return folder, protocol


def run(root, folder):
    validate(root, folder)
    manifest = read(folder / 'dataset_manifest.json')
    for name, expected in manifest['files'].items():
        if sha256(folder / name) != expected:
            raise ValueError('Frozen independent questions changed')
    questions, refs = read(folder / 'questions.json'), read(folder / 'references.json')
    client, metric = LocalClient(folder), evaluator(root)
    for question in questions:
        for method in ('original_reader', 'instructed_reader'):
            path = folder / 'results' / (question['id'] + '-' + method + '.json')
            if not path.exists():
                write_json(path, answer(client, question, refs[question['id']], metric, method))
        base = read(folder / 'results' / (question['id'] + '-instructed_reader.json'))
        for variant, method in (('typed', 'grounded_dates'), ('untyped', 'untyped_dates')):
            path = folder / 'results' / (question['id'] + '-' + method + '.json')
            if not path.exists():
                write_json(path, derived(base, question, refs[question['id']], metric, variant, method))
        summarize(root, folder)
        print(json.dumps({'independent_question': question['id'], 'type': question['type'], 'saved': True}), flush=True)
    return summarize(root, folder)


def analyze_rows(rows, questions, references):
    methods = {}
    for method in METHODS:
        values = [row for row in rows if row['method'] == method]
        methods[method] = {'completed': len(values), 'planned': len(questions),
                           **{key: sum(row[key] for row in values) / len(values) if values else None for key in ('answer_em', 'answer_f1', 'support_f1', 'joint_f1')},
                           'deterministic_applications': sum(row.get('comparison', {}).get('applied', False) for row in values)}
    comparisons = [paired(rows, questions, references, 'grounded_dates', baseline, metric='answer_f1', subset=subset)
                   for baseline in ('instructed_reader', 'original_reader', 'untyped_dates') for subset in ('comparison', 'bridge', 'all')]
    return {'complete': len(rows) == len(questions) * len(METHODS), 'methods': methods, 'primary': comparisons[0], 'comparisons': comparisons}


def summarize(root, folder):
    protocol = validate(root, folder)
    rows = [read(path) for path in (folder / 'results').glob('*.json')]
    report = analyze_rows(rows, read(folder / 'questions.json'), read(folder / 'references.json'))
    receipts = [read(path) for path in (folder / 'requests').glob('*.json')]
    report.update(id=protocol['id'], checked_at=now(), kind='independent_local_grounded_chronology_component',
                  completed_tasks=len(rows), planned_tasks=len(read(folder / 'questions.json')) * len(METHODS),
                  local_requests=len(receipts), paid_api_requests=0, novel_algorithm_claimed=False,
                  usage={key: sum(row.get('response_json', {}).get('usage', {}).get(key, 0) for row in receipts) for key in ('prompt_tokens', 'completion_tokens')})
    write_json(folder / 'summary.json', report)
    write_json(root / 'research/chronology/status.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('development', 'prepare', 'run', 'status'))
    parser.add_argument('--id')
    args = parser.parse_args()
    if args.id and (len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id)):
        parser.error('Exact chronology study ID required')
    if args.command == 'development':
        report = development()
    elif args.command == 'prepare':
        folder, protocol = prepare(folder=ROOT / 'data/chronology_studies' / args.id if args.id else None)
        report = {'id': protocol['id'], 'folder': str(folder)}
    else:
        if not args.id or len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
            parser.error('Exact chronology study ID required')
        folder = ROOT / 'data/chronology_studies' / args.id
        if args.command == 'run':
            from research.stage5_experiments import run_lock
            with run_lock(folder):
                report = run(ROOT, folder)
        else:
            report = summarize(ROOT, folder)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
