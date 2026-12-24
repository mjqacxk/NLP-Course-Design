"""Offline paper inputs, frozen question versions and complete-denominator judging.

No network/model execution, course Gold mutations or provider SDK imports.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3

import numpy as np

from research.paper_protocol import METHODS, DIMENSIONS, content_hash, validate_question_grid, pairwise_tasks, parse_judgment
from research.public_benchmark import ROOT, now, sha256, write_json, prepared_folder, verify_prepared


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def rows(path):
    return [json.loads(line) for line in Path(path).read_text('utf-8-sig').splitlines() if line.strip()]


def write_rows(path, records):
    Path(path).write_bytes(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records).encode())


def parse_questions(text, domain):
    """Import the official user/task/question Markdown grid, never invent missing cells."""
    records = []
    user = task = None
    pending = None
    for line in text.replace('**', '').splitlines():
        value = re.sub(r'^\s*[-*#]+\s*', '', line).strip()
        header = re.match(r'^(User|Task|Question)\s+(\d+)\s*:\s*(.*)$', value, re.I)
        if header:
            kind, number, content = header.groups()
            number = int(number)
            if kind.lower() == 'user':
                user, task, pending = number, None, None
            elif kind.lower() == 'task':
                if user is None:
                    raise ValueError('Task occurs before a user')
                task, pending = number, None
            else:
                if user is None or task is None:
                    raise ValueError('Question occurs before its user/task')
                pending = {'id': f'{domain}-{user}-{task}-{number}', 'domain': domain,
                           'user': user, 'task': task, 'slot': number, 'question': content}
                records.append(pending)
        elif value and pending:
            if value.startswith('```'):
                continue
            pending['question'] += ' ' + value
    validate_question_grid(records)
    return sorted(records, key=lambda row: (row['user'], row['task'], row['slot']))


def freeze_questions(path, domain, origin, source_description, root=ROOT, generation_manifest=None):
    if origin not in {'author_release_unverified', 'regenerated', 'agent_authored'}:
        raise ValueError('Explicit public question provenance is required')
    if not source_description.strip():
        raise ValueError('Question source description is required')
    corpus, resources = prepared_folder(root)
    verify_prepared(corpus)
    if domain not in {row['domain'] for row in resources['domains']}:
        raise ValueError('Questions must bind to a prepared public domain')
    path = Path(path)
    records = rows(path) if path.suffix == '.jsonl' else parse_questions(path.read_text('utf-8-sig'), domain)
    if any(row.get('domain', domain) != domain or any(type(row.get(key)) is not int for key in ('user', 'task', 'slot')) for row in records):
        raise ValueError('Question domain or grid coordinates are invalid')
    records = [{**row, 'domain': domain} for row in sorted(records, key=lambda row: (row['user'], row['task'], row['slot']))]
    dataset_hash = validate_question_grid(records)
    if origin == 'regenerated' and generation_manifest is None:
        raise ValueError('Regenerated questions require their generation manifest')
    generation = None
    if generation_manifest is not None:
        generation_manifest = Path(generation_manifest)
        generation = read(generation_manifest)
        if (generation.get('domain') != domain or generation.get('corpus_version') != resources['version']
                or generation.get('response_sha256') != sha256(path) or not generation.get('model')
                or not generation.get('generated_at') or not generation.get('prompt_sha256')):
            raise ValueError('Question generation provenance does not match response/corpus/model')
    spec = {'schema': 'paper-public-questions-v1', 'domain': domain, 'count': len(records),
            'origin': origin, 'original_paper_authenticity': 'not_independently_verified' if origin == 'author_release_unverified' else 'not_original_paper_questions',
            'source_description': source_description, 'source_file_sha256': sha256(path), 'questions_sha256': dataset_hash,
            'corpus_version': resources['version'], 'corpus_manifest_sha256': resources['manifest_sha256'],
            'generation_provenance': generation, 'course_gold': False}
    ident = content_hash(spec)[:24]
    directory = Path(root) / 'data/public_benchmarks/paper/questions'
    folder = directory / ident
    directory.mkdir(parents=True, exist_ok=True)
    if not folder.exists():
        with TemporaryDirectory(prefix='.questions-', dir=directory) as temporary:
            stage = Path(temporary) / 'dataset'
            stage.mkdir()
            write_rows(stage / 'questions.jsonl', records)
            (stage / 'source.txt').write_bytes(path.read_bytes())
            write_json(stage / 'manifest.json', {'id': ident, 'spec': spec, 'created_at': now(),
                                               'files': {name: sha256(stage / name) for name in ('questions.jsonl', 'source.txt')}})
            stage.rename(folder)
    manifest, _ = load_questions(folder)
    return folder, manifest


def load_questions(folder):
    folder = Path(folder)
    manifest = read(folder / 'manifest.json')
    if content_hash(manifest['spec'])[:24] != manifest['id']:
        raise ValueError('Frozen question manifest changed')
    for name, checksum in manifest['files'].items():
        target = (folder / name).resolve()
        if not target.is_relative_to(folder.resolve()) or sha256(target) != checksum:
            raise ValueError('Frozen question file changed')
    records = rows(folder / 'questions.jsonl')
    if validate_question_grid(records) != manifest['spec']['questions_sha256']:
        raise ValueError('Frozen question content changed')
    return manifest, records


def generation_pack(domain, root=ROOT, excerpt_tokens=2000):
    """Declare the upstream long-document slice repair; create a prompt, never call it."""
    import tiktoken

    corpus, resources = prepared_folder(root)
    manifest = verify_prepared(corpus)
    group = next((row for row in manifest['domains'] if row['domain'] == domain), None)
    if group is None:
        raise ValueError('Domain not prepared')
    if excerpt_tokens < 2 or excerpt_tokens % 2:
        raise ValueError('Excerpt token count must be positive and even')
    encoder = tiktoken.get_encoding('gpt2')
    descriptions, spans = [], []
    half = excerpt_tokens // 2
    for document in group['documents']:
        with (corpus / document['path']).open(encoding='utf-8', newline='') as stream:
            tokens = encoder.encode(stream.read(), disallowed_special=())
        intervals = description_spans(len(tokens), half)
        descriptions.append('\n'.join(encoder.decode(tokens[start:end]) for start, end in intervals))
        spans.append({'document_id': document['id'], 'source_sha256': document['sha256'], 'tokens': len(tokens), 'excerpt_spans': intervals})
    template = read(corpus / 'protocol_templates.json')['question_generation']
    prompt = template.format(description='\n\n'.join(descriptions))
    spec = {'schema': 'paper-question-generation-input-v1', 'domain': domain, 'corpus_version': resources['version'],
            'corpus_manifest_sha256': resources['manifest_sha256'], 'tokenizer': 'tiktoken:gpt2', 'excerpt_tokens': excerpt_tokens,
            'description_policy': 'For long documents use tokens[1000:2000] and tokens[-2000:-1000]; short documents kept whole. Repairs upstream empty end slice; not claimed as exact published prompt input.',
            'source_spans': spans, 'prompt_sha256': content_hash(prompt), 'input_tokens': len(encoder.encode(prompt, disallowed_special=())),
            'model_target_from_source': 'gpt-4o', 'response_received': False, 'authorized': False,
            'code_sha256': sha256(Path(__file__))}
    ident = content_hash(spec)[:24]
    folder = Path(root) / 'data/public_benchmarks/paper/generation_inputs' / ident
    folder.mkdir(parents=True, exist_ok=True)
    prompt_path = folder / 'prompt.txt'
    if prompt_path.exists() and content_hash(prompt_path.read_text('utf-8')) != spec['prompt_sha256']:
        raise ValueError('Existing generation input changed')
    prompt_path.write_bytes(prompt.encode())
    write_json(folder / 'manifest.json', {'id': ident, 'spec': spec})
    return folder, spec


def description_spans(length, half):
    if length <= 2 * (1000 + half):
        return [(0, length)]
    return [(1000, 1000 + half), (length - 1000 - half, length - 1000)]


def export_judging(question_folder, answer_file, output, root=ROOT):
    manifest, questions = load_questions(question_folder)
    corpus, resources = prepared_folder(root)
    if manifest['spec']['corpus_version'] != resources['version']:
        raise ValueError('Question corpus differs from prepared resources')
    template = read(corpus / 'protocol_templates.json')['pairwise_judge']
    answers = rows(answer_file)
    tasks = pairwise_tasks(questions, answers, template)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    spec = {'question_version': manifest['id'], 'question_manifest_sha256': sha256(Path(question_folder) / 'manifest.json'),
            'answers_file_sha256': sha256(answer_file), 'template_sha256': content_hash(template),
            'task_ids': [task['id'] for task in tasks], 'planned_tasks': len(tasks), 'authorized': False, 'model_calls': 0}
    if (output / 'manifest.json').exists() and read(output / 'manifest.json') != spec:
        raise ValueError('Judge export config changed; use a new directory')
    if (output / 'tasks.jsonl').exists() and rows(output / 'tasks.jsonl') != tasks:
        raise ValueError('Judge task contents changed')
    write_rows(output / 'tasks.jsonl', tasks)
    write_json(output / 'manifest.json', spec)
    return spec


def summarize_judging(tasks, raw_responses, *, seed=20261105, draws=5000):
    by_id = {task['id']: task for task in tasks}
    if len(by_id) != len(tasks):
        raise ValueError('Duplicated judge task IDs')
    expected = defaultdict(list)
    for task in tasks:
        expected[(task['question_id'], task['baseline'])].append(task)
    if any(len(group) != 2 or group[0]['order'] != group[1]['order'][::-1] for group in expected.values()):
        raise ValueError('Judge task grid needs exactly both answer orders')
    supplied = {}
    for row in raw_responses:
        if row.get('task_id') not in by_id or row['task_id'] in supplied:
            raise ValueError('Unknown or duplicated judge response task')
        supplied[row['task_id']] = row
    parsed, status, failures = {}, Counter(), []
    for ident, task in by_id.items():
        row = supplied.get(ident)
        if row is None:
            status['not_run'] += 1
        elif row.get('status') != 'success':
            status[row.get('status', 'unknown')] += 1
        else:
            try:
                parsed[ident] = parse_judgment(task, row['output'])
                status['success'] += 1
            except (KeyError, ValueError, TypeError) as exc:
                status['parse_error'] += 1
                failures.append({'task_id': ident, 'error': str(exc)})
    reports = {}
    for baseline in METHODS[:-1]:
        planned = [group for (question, method), group in expected.items() if method == baseline]
        complete = [group for group in planned if all(task['id'] in parsed for task in group)]
        dimensions = {}
        for dimension in DIMENSIONS:
            scores, disagreements = [], 0
            for group in complete:
                winners = [parsed[task['id']]['winners'][dimension] for task in group]
                scores.append(sum(winner == 'lightrag' for winner in winners) / 2)
                disagreements += winners[0] != winners[1]
            ci = None
            if len(scores) >= 2:
                samples = np.random.default_rng(seed).choice(scores, (draws, len(scores)), replace=True).mean(axis=1)
                ci = [float(x) for x in np.quantile(samples, [0.025, 0.975])]
            dimensions[dimension] = {'complete_question_pairs': len(complete), 'planned_question_pairs': len(planned),
                                     'lightrag_win_fraction': float(np.mean(scores)) if scores else None,
                                     'question_bootstrap_ci95': ci, 'order_inconsistent_pairs': disagreements}
        reports[baseline] = dimensions
    return {'kind': 'paper_pairwise_preference_report', 'planned_judgments': len(tasks), 'task_states': dict(status),
            'baselines': reports, 'parse_failures': failures, 'bootstrap_seed': seed, 'bootstrap_draws': draws,
            'notes': 'Both answer orders are averaged within question. Failed/missing tasks remain in planned denominators; preference is not factual answer accuracy. CIs describe question variation, not source-document independence.'}


def journal_execute(folder, tasks, executor, *, max_jobs=None):
    """Local resumable task journal; executor explicitly supplied by offline harness only."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ids = [task['id'] for task in tasks]
    if len(set(ids)) != len(ids) or any(not re.fullmatch('[a-zA-Z0-9_-]+', ident) for ident in ids):
        raise ValueError('Task IDs must be unique safe names')
    manifest = {'tasks_sha256': content_hash(tasks), 'planned': len(tasks)}
    with closing(sqlite3.connect(folder / 'lock.sqlite', timeout=0)) as db:
        db.execute('BEGIN EXCLUSIVE')
        if (folder / 'manifest.json').exists() and read(folder / 'manifest.json') != manifest:
            raise ValueError('Resume task configuration changed')
        write_json(folder / 'manifest.json', manifest)
        count = 0
        for task in tasks:
            path = folder / (task['id'] + '.json')
            if path.exists() or (folder / 'STOP').exists() or max_jobs is not None and count >= max_jobs:
                continue
            write_json(path, {'task_id': task['id'], 'status': 'unknown', 'request_may_have_started': True, 'started_at': now()})
            try:
                output = executor(task)
                write_json(path, {'task_id': task['id'], 'status': 'success', 'output': output, 'completed_at': now()})
            except Exception as exc:
                write_json(path, {'task_id': task['id'], 'status': 'error', 'error': type(exc).__name__, 'message': str(exc), 'completed_at': now()})
            count += 1
    return [read(folder / (task['id'] + '.json')) for task in tasks if (folder / (task['id'] + '.json')).exists()]


def readiness(root=ROOT):
    """Read resources only; production queries do not construct model clients or indexes."""
    versions, invalid = [], []
    for path in sorted((Path(root) / 'data/public_benchmarks/paper/questions').glob('*/manifest.json')):
        try:
            manifest, records = load_questions(path.parent)
            versions.append({'id': manifest['id'], 'domain': manifest['spec']['domain'], 'count': len(records),
                             'origin': manifest['spec']['origin'], 'original_paper_authenticity': manifest['spec']['original_paper_authenticity']})
        except (ValueError, KeyError, OSError):
            invalid.append(path.parent.name)
    inputs = []
    for path in sorted((Path(root) / 'data/public_benchmarks/paper/generation_inputs').glob('*/manifest.json')):
        try:
            manifest = read(path)
            if (content_hash(manifest['spec'])[:24] != manifest['id']
                    or content_hash((path.parent / 'prompt.txt').read_text('utf-8')) != manifest['spec']['prompt_sha256']):
                raise ValueError('Generation input hash changed')
            inputs.append({'id': manifest['id'], 'domain': manifest['spec']['domain'], 'input_tokens': manifest['spec']['input_tokens'],
                           'model_target': manifest['spec']['model_target_from_source'],
                           'prompt_sha256': manifest['spec']['prompt_sha256'], 'authorized': False})
        except (ValueError, KeyError, OSError):
            invalid.append(path.parent.name)
    distinct_inputs = {}
    for value in inputs:
        key = (value['domain'], value['prompt_sha256'], value['model_target'])
        distinct_inputs[key] = value
    baseline_directory = Path(root) / 'research/independent_baselines'
    def baseline_probe(name, script, checksum_field):
        path = baseline_directory / name
        if not path.is_file():
            return {}
        value = read(path)
        current = Path(root) / script
        if not current.is_file() or value.get(checksum_field) != sha256(current):
            return {}
        return value

    graph = baseline_probe('graphrag-probe.json', 'research/graphrag_probe.py', 'script_sha256')
    rq = baseline_probe('rq-probe.json', 'research/rq_probe.py', 'probe_sha256')
    return {'kind': 'public_paper_execution_readiness', 'authorized': False, 'model_calls': 0,
            'question_versions': versions, 'invalid_versions': invalid, 'generation_inputs': list(distinct_inputs.values()),
            'adapters': {'naive': 'independent_dense_adapter_fixture_verified', 'lightrag': 'modern_official_hybrid_adapter_fixture_verified',
                         'rq_rag': 'official_control_flow_fixture_verified_checkpoint_not_loaded' if rq.get('fixture_only') else 'not_implemented',
                         'hyde': 'independent_query_hypothesis_average_fixture_verified',
                         'graphrag': 'official_structural_probe_verified_full_runner_pending' if graph.get('fixture_only') else 'not_implemented'},
            'baseline_probes': {
                'graphrag': {'verified': bool(graph.get('fixture_only')), 'version': graph.get('packages', {}).get('graphrag'),
                             'fixture_only': graph.get('fixture_only'), 'communities': graph.get('official_leiden_communities'),
                             'compatibility_override': graph.get('compatibility_override')},
                'rq_rag': {'verified': bool(rq.get('fixture_only')), 'checkpoint_loaded': rq.get('checkpoint_loaded', False),
                           'source_commit': rq.get('source', {}).get('commit'), 'final_paths': rq.get('final_paths')},
            },
            'original_paper_questions_confirmed': 0, 'paid_execution_entrypoint': False,
            'contracts': ['question_import_and_content_freeze', 'ID_and_text_hash_answer_alignment', 'AB_BA_task_export',
                          'four_dimension_parse_and_full_denominators', 'resumable_offline_journal'],
            'remaining': ['Obtain original paper question artifact or generate a declared replacement version.',
                          'Confirm paper result code, model snapshots and embedding; modern adapters do not prove paper parity.',
                          'Load and validate the trained RQ-RAG checkpoint and non-oracle selection; finish real-data GraphRAG indexing/query orchestration.',
                          'Bind budget, provider model limits and original raw responses before any real execution.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    generation = actions.add_parser('generation-input')
    generation.add_argument('--domain', required=True)
    actions.add_parser('preflight')
    freeze = actions.add_parser('freeze-questions')
    freeze.add_argument('--input', type=Path, required=True)
    freeze.add_argument('--domain', required=True)
    freeze.add_argument('--origin', choices=('author_release_unverified', 'regenerated', 'agent_authored'), required=True)
    freeze.add_argument('--source-description', required=True)
    freeze.add_argument('--generation-manifest', type=Path)
    judge = actions.add_parser('export-judging')
    judge.add_argument('--questions', type=Path, required=True)
    judge.add_argument('--answers', type=Path, required=True)
    judge.add_argument('--output', type=Path, required=True)
    summarize = actions.add_parser('summarize-judging')
    summarize.add_argument('--tasks', type=Path, required=True)
    summarize.add_argument('--responses', type=Path, required=True)
    summarize.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'generation-input':
        folder, spec = generation_pack(args.domain)
        print(json.dumps({'folder': str(folder), 'domain': args.domain, 'input_tokens': spec['input_tokens'], 'authorized': False}))
    elif args.action == 'preflight':
        status = readiness()
        status['code_sha256'] = {name: sha256(ROOT / name) for name in ('research/paper_workflow.py', 'research/paper_core.py', 'research/paper_protocol.py')}
        write_json(ROOT / 'research/paper_workflow/preflight.json', status)
        print(json.dumps(status))
    elif args.action == 'freeze-questions':
        folder, manifest = freeze_questions(args.input, args.domain, args.origin, args.source_description, generation_manifest=args.generation_manifest)
        print(json.dumps({'folder': str(folder), 'version': manifest['id'], 'course_gold': False}))
    elif args.action == 'export-judging':
        print(json.dumps(export_judging(args.questions, args.answers, args.output)))
    elif args.action == 'summarize-judging':
        report = summarize_judging(rows(args.tasks), rows(args.responses))
        write_json(args.output, report)
        print(json.dumps({'planned_judgments': report['planned_judgments'], 'task_states': report['task_states']}))


if __name__ == '__main__':
    main()
