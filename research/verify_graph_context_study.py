"""Independent replay, raw-request binding and protected-parent checks; no model calls."""

import argparse
import json
import sqlite3
from collections import Counter
from pathlib import Path

from backend.config import ROOT, Settings
from backend.live_pilot_status import ledger
from research.graph_context_packing import pack
from research.graph_context_study import read, validate
from research.hotpot_qa_core import QA_SYSTEM, QuestionGraph, official_metrics, pack_prompt, parse_answer, source_documents
from research.hotpot_model_pilot import now, write_json
from research.paper_protocol import content_hash
from research.public_benchmark import sha256


def verify(root, folder):
    plan, tasks = validate(root, folder)
    config = plan['spec']['config']
    parent = root / 'data/hotpot_model_pilots' / config['parent_pilot']
    archive = read(parent / 'artifact_manifest.json')['files']
    for name, expected in archive.items():
        if sha256(parent / name) != expected:
            raise ValueError('Protected parent changed: ' + name)
    questions = read(parent / 'questions.json')
    by_id = {question['id']: question for question in questions}
    references = read(parent / 'references.json')
    if len({task['id'] for task in tasks}) != len(questions) * len(config['methods']):
        raise ValueError('Missing or duplicate method tasks')
    prompts, relation_counts, old_relation_counts = {}, Counter(), []
    for question in questions:
        qid = question['id']
        documents = source_documents(question['documents'])
        graph = QuestionGraph(parent / 'graphs' / qid, qid, documents, None)
        retrieval = read(parent / 'retrievals' / (qid + '.json'))
        original = read(parent / 'results' / (qid + '-lightrag_full.json'))
        if original.get('execution_error'):
            continue
        old_prompt, _ = pack_prompt(question['question'], documents, retrieval['ranks']['lightrag_full'], retrieval['graph']['data'], graph.sources)
        if content_hash(old_prompt) != original['prompt_sha256']:
            raise ValueError('Original generation prompt no longer replays')
        old_relation_counts.append(sum(row['kind'] == 'relationships' for row in json.loads(old_prompt)['graph']))
        for method in config['methods']:
            task = next(row for row in tasks if row['id'] == qid + '-' + method)
            prompt, evidence = pack(question['question'], documents, retrieval['ranks']['lightrag_full'],
                                    retrieval['graph']['data'], graph.sources, method,
                                    **{key: config['parameters'][key] for key in ('graph_tokens', 'relation_tokens', 'context_tokens')},
                                    limit=config['parameters']['paragraph_limit'])
            if prompt != task['prompt'] or evidence != task['evidence'] or content_hash(prompt) != task['prompt_sha256']:
                raise ValueError('Frozen input replay differs')
            if json.loads(prompt)['passages'] != json.loads(old_prompt)['passages']:
                raise ValueError('Changed raw-passage context')
            if evidence['graph_tokens'] > 1500 or evidence['context_tokens'] > 6000 or evidence['label_accessed']:
                raise ValueError('Context constraints violated')
            relation_counts[method] += evidence['relationships']
            key = 'llm-' + content_hash([prompt, QA_SYSTEM, [], False])[:32]
            prompts['live-' + key] = task
    raw = [(path, read(path)) for path in (folder / 'requests').glob('*.json')]
    for path, row in raw:
        task = prompts.get(row.get('operation_id'))
        body = row.get('request_json', {})
        if not task or body.get('model') != 'deepseek-flash' or body.get('thinking') != {'type': 'disabled'}:
            raise ValueError('Unexpected model or unbound raw request: ' + path.name)
        if body.get('messages') != [{'role': 'system', 'content': QA_SYSTEM}, {'role': 'user', 'content': task['prompt']}]:
            raise ValueError('Real model input does not match frozen evidence')
        if body.get('max_tokens') != config['generator']['max_output_tokens'] or body.get('temperature') != 0:
            raise ValueError('Changed generator settings')
    rows = [read(path) for path in (folder / 'results').glob('*.json')]
    for result in rows:
        task = next(task for task in tasks if task['id'] == result['question_id'] + '-' + result['method'])
        if 'terminal_parent_failure' in task:
            if result.get('new_requests') != 0 or not result.get('parent_failure_retained') or not result.get('execution_error'):
                raise ValueError('Original failed graph not retained')
            continue
        if not result.get('execution_error'):
            if result.get('prompt_sha256') != task['prompt_sha256'] or result['evidence'] != task['evidence']:
                raise ValueError('Answer context differs from plan')
            key = 'llm-' + content_hash([task['prompt'], QA_SYSTEM, [], False])[:32]
            journal = read(folder / 'tasks' / (key + '.json'))
            if journal.get('status') != 'success' or journal['result'] != result['raw_answer']:
                raise ValueError('Answer does not match persistent model response')
            matches = [row for _, row in raw if row.get('operation_id') == 'live-' + key and row.get('status_code') == 200]
            if len(matches) != 1 or matches[0]['response_json']['choices'][0]['message']['content'] != result['raw_answer']:
                raise ValueError('Answer does not match raw response')
            if not result.get('parse_error') and parse_answer(result['raw_answer'], task['evidence']['visible_source_ids']) != result['parsed']:
                raise ValueError('Parsed answer differs from raw response')
    summary = read(folder / 'summary.json')
    score = official_metrics(root / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py', plan['spec']['evaluator']['sha256'])
    comparisons = []
    for result in rows:
        qid = result['question_id']
        answer = result['parsed']['answer'] if result['parsed'] else ''
        ref = references[qid]
        base = read(parent / 'results' / (qid + '-lightrag_full.json'))
        base_answer = base['parsed']['answer'] if base['parsed'] else ''
        f1 = float(score['f1_score'](answer, ref['answer'])[0])
        base_f1 = float(score['f1_score'](base_answer, ref['answer'])[0])
        comparisons.append({'question_id': qid, 'question': by_id[qid]['question'], 'type': by_id[qid]['type'],
                            'method': result['method'], 'reference_answer': ref['answer'], 'answer': answer,
                            'original_answer': base_answer, 'answer_f1': f1, 'original_f1': base_f1,
                            'difference': f1 - base_f1, 'gold_documents': ref['gold_documents']})
    for method in config['methods']:
        values = [row['answer_f1'] for row in comparisons if row['method'] == method]
        if values and abs(sum(values) / len(values) - summary['methods'][method]['answer_f1']) > 1e-12:
            raise ValueError('Published metric differs from independent calculation')
    budget = ledger(folder / 'model_state/llm_usage.sqlite', 'graph-packing-' + plan['id'])
    if budget['requests'] != len(raw) or budget['requests'] > config['caps']['llm_requests']:
        raise ValueError('Raw request count and budget differ')
    for key, cap in (('input_tokens_charged_to_cap', 'input_tokens'), ('output_tokens_charged_to_cap', 'output_tokens'), ('cost_charged_to_cap', 'usd')):
        if budget[key] > config['caps'][cap]:
            raise ValueError('Budget exceeded')
    if (folder / 'model_state/kg_embedding_tokens.sqlite').exists():
        raise ValueError('Unexpected embedding ledger')
    recovery = read(folder / 'network_recovery.json') if (folder / 'network_recovery.json').exists() else []
    if sum(row['extra_attempts_reserved'] for row in recovery) > config['network_recovery']['max_extra_attempts']:
        raise ValueError('Recovery allowance exceeded')
    if any(row['unknown_usage_released'] for row in recovery):
        raise ValueError('Unknown usage was released')
    settings = Settings(root=root)
    secrets = [value.encode() for value in (settings.llm_key, settings.embed_key) if value]
    for path in folder.rglob('*'):
        if path.is_file() and path.suffix in ('.json', '.jsonl') and any(secret in path.read_bytes() for secret in secrets):
            raise ValueError('Credential in experiment artifact')
    with sqlite3.connect((root / 'tmp/independent_baselines/catalog-before.sqlite').as_uri() + '?mode=ro', uri=True) as before:
        with sqlite3.connect((root / 'data/catalog.sqlite').as_uri() + '?mode=ro', uri=True) as current:
            counts = {}
            for table in ('documents', 'pages', 'pages_fts', 'index_documents', 'chunk_sources'):
                a = sorted(before.execute(f'SELECT * FROM "{table}"').fetchall(), key=repr)
                b = sorted(current.execute(f'SELECT * FROM "{table}"').fetchall(), key=repr)
                if a != b:
                    raise ValueError('Course catalog changed: ' + table)
                counts[table] = len(b)
    protected = read(root / 'tmp/independent_baselines/protected.json')
    for name, expected in protected.items():
        if sha256(root / name) != expected:
            raise ValueError('Protected course artifact changed: ' + name)
    report = {'id': plan['id'], 'checked_at': now(), 'completed_tasks': len(rows), 'planned_tasks': len(tasks),
              'complete': len(rows) == len(tasks), 'raw_model_requests_verified': len(raw),
              'original_contexts_without_relations': sum(value == 0 for value in old_relation_counts),
              'graph_relationship_records_by_method': dict(relation_counts), 'raw_passages_identical': True,
              'sealed_parent_files_unchanged': len(archive), 'protected_course_files_unchanged': len(protected),
              'catalog_tables_unchanged': counts, 'new_embedding_requests': 0, 'new_graph_build_requests': 0,
              'model_budget': budget, 'credential_leaks': 0, 'independent_test': False,
              'api_requests_sent_by_verifier': 0}
    write_json(folder / 'verification.json', report)
    write_json(folder / 'cases.json', comparisons)
    write_json(root / 'research/graph_context/verification.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
        parser.error('Exact study ID required')
    print(json.dumps(verify(ROOT, Path(ROOT) / 'data/graph_context_studies' / args.id), ensure_ascii=False))


if __name__ == '__main__':
    main()
