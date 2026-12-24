"""Replay sealed graph retrievals with bounded real answer calls; new grant required."""

import argparse
import asyncio
import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from backend.config import ROOT, Settings
from backend.embedding import ModelUnavailable
from backend.llm import DeepSeekClient
from research.graph_context_packing import pack
from research.hotpot_qa_core import QA_SYSTEM, ModelSession, QuestionGraph, official_metrics, pack_prompt, parse_answer, source_documents
from research.hotpot_model_analysis import paired
from research.hotpot_model_pilot import now, write_json
from research.hotpot_network_recovery import NETWORK_ERRORS
from research.live_pilot_analysis import usage
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.stage5_experiments import RecordingTransport, run_lock

CODE = ('research/graph_context_packing.py', 'research/graph_context_study.py', 'research/evidence_selector.py',
        'research/hotpot_qa_core.py', 'research/hotpot_model_analysis.py', 'research/hotpot_model_pilot.py',
        'research/hotpot_network_recovery.py', 'research/live_pilot.py', 'research/live_pilot_analysis.py',
        'research/stage5_experiments.py', 'research/public_benchmark.py', 'research/paper_protocol.py',
        'backend/config.py', 'backend/llm.py', 'backend/budget.py')


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def prepare(root=ROOT):
    root = Path(root)
    config = read(root / 'research/configs/graph_context_study_v1.json')
    parent = root / 'data/hotpot_model_pilots' / config['parent_pilot']
    archive = read(parent / 'artifact_manifest.json')
    questions = read(parent / 'questions.json')
    inputs, tasks, original = {}, [], []
    for name in ('questions.json', 'references.json', 'protocol.json', 'plan.json', 'artifact_manifest.json'):
        inputs[name] = sha256(parent / name)
    for question in questions:
        ident = question['id']
        documents = source_documents(question['documents'])
        graph = QuestionGraph(parent / 'graphs' / ident, ident, documents, None)
        source_path = parent / 'retrievals' / (ident + '.json')
        retrieval = read(source_path)
        inputs[source_path.relative_to(parent).as_posix()] = sha256(source_path)
        if inputs[source_path.relative_to(parent).as_posix()] != archive['files'][source_path.relative_to(parent).as_posix()]:
            raise ValueError('Sealed retrieval changed')
        baseline_path = parent / 'results' / (ident + '-lightrag_full.json')
        baseline = read(baseline_path)
        for method in ('bge', 'hyde', 'lightrag_full'):
            path = parent / 'results' / (ident + '-' + method + '.json')
            key = path.relative_to(parent).as_posix()
            if sha256(path) != archive['files'][key]:
                raise ValueError('Sealed baseline changed')
            inputs[key] = sha256(path)
        if not baseline.get('execution_error'):
            original_prompt, original_meta = pack_prompt(question['question'], documents, retrieval['ranks']['lightrag_full'],
                                                        retrieval['graph']['data'], graph.sources)
            if content_hash(original_prompt) != baseline['prompt_sha256']:
                raise ValueError('Cannot reproduce sealed original answer prompt')
            original.append({'question_id': ident, **original_meta,
                             'relationships': sum(row['kind'] == 'relationships' for row in json.loads(original_prompt)['graph'])})
        for method in config['methods']:
            task = {'id': ident + '-' + method, 'question_id': ident, 'type': question['type'], 'method': method}
            if baseline.get('execution_error'):
                tasks.append({**task, 'terminal_parent_failure': baseline['execution_error']})
                continue
            prompt, meta = pack(question['question'], documents, retrieval['ranks']['lightrag_full'],
                                retrieval['graph']['data'], graph.sources, method,
                                **{key: config['parameters'][key] for key in ('graph_tokens', 'relation_tokens', 'context_tokens')},
                                limit=config['parameters']['paragraph_limit'])
            if meta['selected_paragraphs'] != baseline['evidence']['selected_paragraphs']:
                raise ValueError('Graph packing changed the original raw-passage evidence')
            tasks.append({**task, 'prompt': prompt, 'prompt_sha256': content_hash(prompt), 'evidence': meta})
    settings = Settings(root=root)
    if settings.llm_missing:
        raise ValueError('Local DeepSeek configuration incomplete')
    spec = {'config': config, 'parent_files_sha256': inputs, 'tasks_sha256': content_hash(tasks),
            'llm': {'model': settings.llm_model, 'url': settings.llm_url, 'revision': settings.llm_revision},
            'system_sha256': content_hash(QA_SYSTEM), 'code_sha256': {name: sha256(root / name) for name in CODE},
            'evaluator': read(root / 'research/hotpot_model_pilot/evaluator-source.json'),
            'independent_test': False, 'course_gold': False}
    ident = content_hash(spec)[:24]
    folder = root / 'data/graph_context_studies' / ident
    plan = {'id': ident, 'spec': spec, 'planned_method_tasks': len(tasks),
            'eligible_model_answers': sum('prompt' in task for task in tasks), 'parent_graph_failures_retained': sum('prompt' not in task for task in tasks),
            'approved': False, 'estimated_peak_usd': config['estimates']['peak_usd']}
    if (folder / 'plan.json').exists() and read(folder / 'plan.json') != plan:
        raise ValueError('Frozen context-packing plan changed')
    write_json(folder / 'plan.json', plan)
    write_json(folder / 'tasks_manifest.json', tasks)
    write_json(root / 'research/graph_context/plan.json', plan)
    write_json(root / 'research/graph_context/offline_packing.json', {
        'id': ident, 'eligible_model_answers': plan['eligible_model_answers'],
        'original_graphs_with_no_relations': sum(row['relationships'] == 0 for row in original),
        'original_records': original,
        'packed_records': [{'question_id': t['question_id'], 'method': t['method'], **t['evidence']} for t in tasks if 'evidence' in t],
        'model_requests': 0})
    return folder, plan


def validate(root, folder):
    plan = read(folder / 'plan.json')
    if content_hash(plan['spec'])[:24] != plan['id']:
        raise ValueError('Context-packing plan hash mismatch')
    for name, expected in plan['spec']['code_sha256'].items():
        if sha256(Path(root) / name) != expected:
            raise ValueError('Context-packing code changed: ' + name)
    tasks = read(folder / 'tasks_manifest.json')
    if content_hash(tasks) != plan['spec']['tasks_sha256']:
        raise ValueError('Frozen model prompts changed')
    parent = Path(root) / 'data/hotpot_model_pilots' / plan['spec']['config']['parent_pilot']
    for name, expected in plan['spec']['parent_files_sha256'].items():
        if sha256(parent / name) != expected:
            raise ValueError('Sealed parent data changed')
    return plan, tasks


def configure(root, folder, plan):
    s = copy.copy(Settings(root=Path(root)))
    binding = plan['spec']['llm']
    if {'model': s.llm_model, 'url': s.llm_url, 'revision': s.llm_revision} != binding:
        raise ValueError('DeepSeek configuration changed')
    config = plan['spec']['config']
    s.data_dir = folder / 'model_state'
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.enabled = True
    s.max_calls = config['caps']['llm_requests']
    s.llm_input_cap = config['caps']['input_tokens']
    s.llm_output_cap = config['caps']['output_tokens']
    s.llm_usd_cap = config['caps']['usd']
    s.llm_input_price, s.llm_output_price, s.llm_cache_price = (config['prices'][key] for key in ('input', 'output', 'cache_hit'))
    s.llm_max_output = config['generator']['max_output_tokens']
    s.llm_retries = config['http_max_retries']
    s.llm_budget_id = 'graph-packing-' + plan['id']
    s.llm_authorization = folder / 'authorization.json'
    s.kg_scope = {'kind': 'sealed-graph-context-ablation', 'parent': config['parent_pilot'], 'pages': []}
    return s


def authorize(root, folder, plan_id, note):
    plan, _ = validate(root, folder)
    if plan_id != plan['id'] or not note.strip():
        raise ValueError('Exact new plan and explicit budget approval required')
    s = configure(root, folder, plan)
    client = DeepSeekClient(s)
    grant = {'approved': True, 'plan_id': plan_id, 'plan_sha256': sha256(folder / 'plan.json'),
             'approval_note': note, 'approved_at': now(), 'index_id': s.index_id, 'llm_spec': s.llm_spec,
             'llm_caps': client.ledger.caps, 'network_recovery': plan['spec']['config']['network_recovery']}
    write_json(s.llm_authorization, grant)
    return grant


def recover_network(folder, plan, task_key):
    grant = read(folder / 'authorization.json')
    rule = plan['spec']['config']['network_recovery']
    if grant.get('network_recovery') != rule:
        return False
    history_path = folder / 'network_recovery.json'
    history = read(history_path) if history_path.exists() else []
    if any(row['component'] == task_key for row in history) or sum(row['extra_attempts_reserved'] for row in history) + 2 > rule['max_extra_attempts']:
        return False
    path = folder / 'tasks' / (task_key + '.json')
    component = read(path) if path.exists() else {}
    if component.get('status') != 'error':
        return False
    records = [(p, read(p)) for p in (folder / 'requests').glob('*.json') if read(p).get('operation_id') == 'live-' + task_key]
    if len(records) != 2 or any(row.get('error') not in NETWORK_ERRORS or row.get('response_json') is not None for _, row in records):
        return False
    target = folder / 'recovery' / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return False
    write_json(history_path, history + [{'component': task_key, 'extra_attempts_reserved': 2, 'at': now(),
                                       'unknown_usage_released': False, 'original_sha256': sha256(path)}])
    path.rename(target)
    return True


async def execute(root, folder):
    plan, tasks = validate(root, folder)
    grant_path = folder / 'authorization.json'
    grant = read(grant_path) if grant_path.exists() else {}
    if grant.get('approved') is not True or grant.get('plan_id') != plan['id'] or grant.get('plan_sha256') != sha256(folder / 'plan.json'):
        raise ModelUnavailable('Matching new context-packing budget not approved; no model requests sent')
    s = configure(root, folder, plan)
    client = DeepSeekClient(s, transport=RecordingTransport(folder / 'requests', (s.llm_key,)))
    client.require()
    session = ModelSession(SimpleNamespace(llm=client.llm), folder)
    try:
        for task in tasks:
            path = folder / 'results' / (task['id'] + '.json')
            if path.exists():
                continue
            result = {key: task[key] for key in ('question_id', 'type', 'method')}
            if 'terminal_parent_failure' in task:
                write_json(path, {**result, 'parsed': None, 'raw_answer': '', 'execution_error': task['terminal_parent_failure'],
                                  'parse_error': None, 'parent_failure_retained': True, 'new_requests': 0, 'completed_at': now()})
                continue
            task_key = 'llm-' + content_hash([task['prompt'], QA_SYSTEM, [], False])[:32]
            started = time.perf_counter()
            try:
                try:
                    output = await session.llm(task['prompt'], QA_SYSTEM)
                except Exception:
                    if not recover_network(folder, plan, task_key):
                        raise
                    output = await session.llm(task['prompt'], QA_SYSTEM)
                parsed, error = None, None
                try:
                    parsed = parse_answer(output, task['evidence']['visible_source_ids'])
                except (ValueError, TypeError) as exc:
                    error = str(exc)
                result.update(parsed=parsed, raw_answer=output, parse_error=error, evidence=task['evidence'],
                              prompt_sha256=task['prompt_sha256'], elapsed_s=time.perf_counter() - started, completed_at=now())
            except ModelUnavailable:
                raise
            except Exception as exc:
                result.update(parsed=None, raw_answer='', execution_error=type(exc).__name__ + ': ' + str(exc),
                              parse_error=None, evidence=task['evidence'], elapsed_s=time.perf_counter() - started, completed_at=now())
            write_json(path, result)
            summarize(root, folder, client)
            print(json.dumps({'task': task['id'], 'saved': True, 'failed': bool(result.get('execution_error'))}), flush=True)
    finally:
        summarize(root, folder, client)


def summarize(root, folder, client=None):
    plan, _ = validate(root, folder)
    parent = Path(root) / 'data/hotpot_model_pilots' / plan['spec']['config']['parent_pilot']
    questions, refs = read(parent / 'questions.json'), read(parent / 'references.json')
    evaluator = plan['spec']['evaluator']
    score = official_metrics(Path(root) / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py', evaluator['sha256'])
    rows = [read(path) for path in sorted((folder / 'results').glob('*.json'))]
    for method in ('bge', 'hyde', 'lightrag_full'):
        rows += [read(parent / 'results' / (q['id'] + '-' + method + '.json')) for q in questions]
    for row in rows:
        answer = row['parsed']['answer'] if row['parsed'] else ''
        row['answer_em'] = float(score['exact_match_score'](answer, refs[row['question_id']]['answer']))
        row['answer_f1'] = float(score['f1_score'](answer, refs[row['question_id']]['answer'])[0])
    methods = {}
    for method in (*plan['spec']['config']['methods'], 'lightrag_full', 'bge', 'hyde'):
        values = [row for row in rows if row['method'] == method]
        methods[method] = {'completed': len(values), 'planned': len(questions),
                           'answer_em': float(np.mean([r['answer_em'] for r in values])) if values else None,
                           'answer_f1': float(np.mean([r['answer_f1'] for r in values])) if values else None,
                           'execution_failures': sum(bool(r.get('execution_error')) for r in values),
                           'parse_errors': sum(bool(r.get('parse_error')) for r in values)}
    primary = plan['spec']['config']['primary']
    comparison = paired(rows, questions, refs, primary['candidate'], primary['comparator'], metric='answer_f1')
    comparisons = [paired(rows, questions, refs, candidate, baseline, subset=subset, metric='answer_f1')
                   for candidate in plan['spec']['config']['methods'] for baseline in ('lightrag_full', 'hyde')
                   for subset in ('all', 'bridge', 'comparison')]
    own = [row for row in rows if row['method'] in plan['spec']['config']['methods']]
    receipts = [(p, read(p)) for p in (folder / 'requests').glob('*.json')]
    report = {'id': plan['id'], 'checked_at': now(), 'kind': 'graph_context_development_ablation',
              'completed_tasks': len(own), 'planned_tasks': plan['planned_method_tasks'],
              'complete': len(own) == plan['planned_method_tasks'], 'methods': methods, 'primary': comparison,
              'comparisons': comparisons,
              'answer_cases': [{key: row.get(key) for key in ('question_id', 'method', 'parsed', 'answer_em', 'answer_f1', 'execution_error', 'parse_error')}
                               for row in rows],
              'independent_test': False, 'course_gold': False, 'novel_algorithm_claimed': False,
              'usage': usage(receipts), 'execution_source': 'same sealed graphs, same raw passages; graph packing only',
              'readout_state': 'development_only_requires_independent_validation'}
    if client:
        report['llm_budget'] = client.ledger.status()
    elif (folder / 'summary.json').exists():
        report['llm_budget'] = read(folder / 'summary.json').get('llm_budget')
    write_json(folder / 'summary.json', report)
    write_json(folder / 'scored_results.json', rows)
    write_json(Path(root) / 'research/graph_context/status.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'authorize', 'run', 'status'))
    parser.add_argument('--id')
    parser.add_argument('--approval-note', default='')
    args = parser.parse_args()
    if args.command == 'prepare':
        folder, plan = prepare()
        print(json.dumps({'id': plan['id'], 'planned_tasks': plan['planned_method_tasks'], 'eligible_model_answers': plan['eligible_model_answers'],
                          'caps': plan['spec']['config']['caps'], 'folder': str(folder)}, ensure_ascii=False))
        return
    if not args.id or len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
        parser.error('Exact context study ID required')
    folder = ROOT / 'data/graph_context_studies' / args.id
    if args.command == 'authorize':
        authorize(ROOT, folder, args.id, args.approval_note)
        print(json.dumps({'approved': True, 'id': args.id}))
    elif args.command == 'status':
        print(json.dumps(summarize(ROOT, folder), ensure_ascii=False))
    else:
        with run_lock(folder):
            asyncio.run(execute(ROOT, folder))


if __name__ == '__main__':
    main()
