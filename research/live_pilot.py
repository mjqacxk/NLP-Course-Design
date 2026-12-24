"""Bounded real-model development pilot; plan/status are free, run needs a matching grant."""

import argparse
import asyncio
import copy
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from backend.config import ROOT, Settings
from backend.context import operation_id
from backend.embedding import ModelUnavailable
from backend.llm import DeepSeekClient
from backend.models import Provider
from backend.parsing import digest
from backend.pilot import graph_embedding
from backend.quality import fingerprint
from backend.store import now
from backend.text_baseline import TextBaseline
from research.corpus_snapshot import load_snapshot, runtime_index
from research.stage5_experiments import RecordingTransport, run_lock, write
from research.text_runners import ANSWER_SYSTEM, HYDE_TEMPLATE, grounded_answer

SNAPSHOT = '8d571a70dadc35c1a7aab254'
METHODS = ('bm25', 'bge', 'hyde', 'hyde_anchor', 'hyde_hypothesis_only', 'lightrag')
CAPS = {'llm_requests': 160, 'input_tokens': 600000, 'output_tokens': 160000, 'usd': 0.40,
        'embedding_requests': 120, 'embedding_tokens': 60000, 'cny': 0}
PRICES = {'input': 0.30, 'output': 1.20, 'cache_hit': 0.006, 'embedding': 0}
CODE = ('research/live_pilot.py', 'research/text_runners.py', 'research/corpus_snapshot.py',
        'research/stage5_experiments.py', 'backend/text_baseline.py', 'backend/models.py',
        'backend/llm.py', 'backend/embedding.py', 'backend/budget.py', 'backend/pilot.py')


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def select_questions(materials, sources, count=12):
    pages = {(row['document_id'], page) for row in sources
             for page in range(row['page_start'], row['page_end'] + 1)}
    groups = {}
    for row in materials['items']:
        if (row['category'] == 'unanswerable' or row.get('requires_image')
                or not row.get('gold_evidence')
                or any((ev['document_id'], ev['page']) not in pages for ev in row['gold_evidence'])):
            continue
        groups.setdefault(row['category'], []).append(row)
    for values in groups.values():
        values.sort(key=lambda row: (row.get('recommendation_rank') or 999, row['id']))
    selected = []
    while len(selected) < count and any(groups.values()):
        for category in sorted(groups):
            if groups[category] and len(selected) < count:
                row = groups[category].pop(0)
                selected.append({key: row[key] for key in ('id', 'question', 'reference_answer', 'category', 'gold_evidence')})
    if len(selected) < count:
        raise ValueError('Not enough non-image development questions within frozen sources')
    return selected


def proposal(root=ROOT):
    root = Path(root)
    snapshot_folder = root / 'data/research_snapshots' / SNAPSHOT
    snapshot = load_snapshot(snapshot_folder)
    source = root / 'research/stage6/materials.json'
    questions = select_questions(read(source), read(snapshot_folder / 'sources.json'))
    base = Settings(root=root)
    if base.llm_missing or base.embedding_missing:
        raise ValueError('Local model configuration is incomplete; do not send secrets to chat')
    spec = {
        'schema': 'real-development-pilot-v1', 'run_type': 'exploratory_development', 'course_gold': False,
        'snapshot': {'id': SNAPSHOT, 'manifest_sha256': digest(snapshot_folder / 'manifest.json')},
        'index_id': snapshot['index_id'], 'question_source_sha256': digest(source), 'questions': questions,
        'question_review_state': 'agent_drafts_not_human_gold', 'methods': list(METHODS), 'repeats': 1,
        'generator': {'model': base.llm_model, 'url': base.llm_url, 'revision_target': base.llm_revision,
                      'thinking': 'disabled', 'temperature_requested': 0, 'max_output_tokens': 2048},
        'embedding': base.embedding_spec, 'hypotheses': 1, 'anchor_query_weight': 0.75,
        'reference_hyde_query_weight': 0.5, 'context_tokens': 6000, 'top_chunks': 8,
        'synthesis': 'common_text_source_only_generation_after_each_retriever',
        'graph_mode': 'official_hybrid', 'prices_usd_per_million_peak_upper': PRICES,
        'caps': CAPS, 'concurrency': 1, 'max_retries': 1,
        'answer_system_sha256': fingerprint(ANSWER_SYSTEM), 'hyde_prompt_sha256': fingerprint(HYDE_TEMPLATE),
        'code_sha256': {name: digest(root / name) for name in CODE},
        'exposure': 'All selected candidates are existing development data; no independent-test claim.',
        'comparison': 'HyDE anchor is a prespecified exploratory retrieval variant, not a proven novel method.',
        'metrics': 'Draft-source page Hit@8 / coverage and output provenance; no human accuracy or faithfulness claim.',
    }
    identity = fingerprint(spec)[:24]
    folder = root / 'data/research_live_pilots' / identity
    plan = {'id': identity, 'spec': spec, 'planned_answers': len(questions) * len(METHODS),
            'estimated_llm_requests_without_retry': len(questions) * (len(METHODS) + 2),
            'estimated_input_tokens': [120000, 400000], 'estimated_output_tokens': [25000, 85000],
            'estimated_cost_usd_peak': [0.066, 0.222], 'approved': False}
    if (folder / 'plan.json').exists() and read(folder / 'plan.json') != plan:
        raise ValueError('Frozen pilot plan changed')
    write(folder / 'plan.json', plan)
    write(root / 'research/live_pilot/plan.json', plan)
    return folder, plan


def validate_plan(root, folder):
    plan = read(folder / 'plan.json')
    if fingerprint(plan['spec'])[:24] != plan['id']:
        raise ValueError('Pilot plan hash mismatch')
    amendment_path = folder / 'code_amendment.json'
    amendment = read(amendment_path) if amendment_path.exists() else {}
    if amendment and (amendment.get('plan_id') != plan['id']
                      or amendment.get('plan_sha256') != digest(folder / 'plan.json')
                      or amendment.get('scope_unchanged') is not True
                      or amendment.get('budget_unchanged') is not True or not amendment.get('reason')):
        raise ValueError('Invalid engineering amendment')
    for name, checksum in plan['spec']['code_sha256'].items():
        current = digest(Path(root) / name)
        accepted = amendment.get('files', {}).get(name, {})
        if current != checksum and accepted != {'original': checksum, 'current': current}:
            raise ValueError('Code changed after pilot plan: ' + name)
    snapshot = Path(root) / 'data/research_snapshots' / plan['spec']['snapshot']['id']
    load_snapshot(snapshot)
    if digest(snapshot / 'manifest.json') != plan['spec']['snapshot']['manifest_sha256']:
        raise ValueError('Frozen corpus changed')
    if digest(Path(root) / 'research/stage6/materials.json') != plan['spec']['question_source_sha256']:
        raise ValueError('Question source changed')
    return plan


def configure(root, folder, plan):
    s = copy.copy(Settings(root=Path(root)))
    expected = plan['spec']
    if (s.llm_model != expected['generator']['model'] or s.llm_url != expected['generator']['url']
            or s.embedding_spec != expected['embedding'] or s.llm_revision != expected['generator']['revision_target']):
        raise ValueError('Provider configuration changed after approval plan')
    s.data_dir = folder / 'model_state'
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.enabled = s.embed_enabled = s.kg_embedding_enabled = True
    s.llm_budget_id, s.embed_budget_id = 'live-' + plan['id'], 'live-bge-' + plan['id']
    s.kg_embedding_budget_id = s.embed_budget_id
    s.max_calls, s.llm_input_cap, s.llm_output_cap = (expected['caps'][key] for key in ('llm_requests', 'input_tokens', 'output_tokens'))
    s.llm_usd_cap = expected['caps']['usd']
    s.embed_max_calls = s.kg_embedding_max_calls = expected['caps']['embedding_requests']
    s.kg_embedding_token_cap = expected['caps']['embedding_tokens']
    s.llm_input_price, s.llm_output_price, s.llm_cache_price = (PRICES[key] for key in ('input', 'output', 'cache_hit'))
    s.embed_price = 0
    s.llm_max_output = expected['generator']['max_output_tokens']
    s.llm_retries = s.embed_max_retries = 1
    s.embed_concurrency = 1
    s.embed_batch_size = 4
    s.llm_authorization = folder / 'authorization.json'
    return s


def authorize(root, folder, expected_id, approval_note):
    plan = validate_plan(root, folder)
    if plan['id'] != expected_id or not approval_note.strip():
        raise ValueError('Exact plan ID and explicit budget approval record required')
    s = configure(root, folder, plan)
    client = DeepSeekClient(s)
    grant = {'approved': True, 'plan_id': plan['id'], 'plan_sha256': digest(folder / 'plan.json'),
             'index_id': s.index_id, 'llm_spec': s.llm_spec, 'llm_caps': client.ledger.caps,
             'approved_at': now(), 'approval_note': approval_note, 'scope': 'development_pilot_only'}
    write(s.llm_authorization, grant)
    return grant


class Journal:
    def __init__(self, folder):
        self.folder = Path(folder)

    async def get(self, key, action):
        if (self.folder / 'STOP').exists():
            raise ModelUnavailable('Pilot STOP file is set')
        path = self.folder / 'tasks' / (key + '.json')
        if path.exists():
            saved = read(path)
            if saved['status'] == 'success':
                return saved['result']
            raise ModelUnavailable('Unresolved task requires reconciliation before resending: ' + key)
        operation_id.set('live-' + key)
        started = time.perf_counter()
        write(path, {'id': key, 'status': 'unknown', 'started_at': now()})
        try:
            result = await action()
        except Exception as error:
            write(path, {'id': key, 'status': 'error', 'type': type(error).__name__, 'message': str(error), 'completed_at': now()})
            raise
        write(path, {'id': key, 'status': 'success', 'result': result, 'elapsed_s': time.perf_counter() - started, 'completed_at': now()})
        return result


def draft_page_metrics(question, citations):
    reference = {(row['document_id'], row['page']) for row in question['gold_evidence']}
    delivered = {(row['document_id'], page) for row in citations
                 for page in range(row['page_start'], row['page_end'] + 1)}
    return {'draft_page_hit': int(bool(reference & delivered)),
            'draft_page_coverage': len(reference & delivered) / len(reference) if reference else None,
            'draft_reference_pages': len(reference), 'delivered_pages': len(delivered),
            'human_gold': False, 'answer_accuracy': None, 'faithfulness': None}


def citation_audit(answer):
    allowed = {(row['document_id'], row['chunk_id']): row for row in answer['citations']}
    referenced = set(re.findall(r'\[SOURCE document=([^\s\]]+) chunk=([^\s\]]+)\]', answer['answer']))
    unknown = sorted(referenced - set(allowed))
    return {'exact_source_markers': len(referenced), 'unknown_markers': [list(pair) for pair in unknown],
            'format_and_identity_valid': bool(referenced) and not unknown,
            'cited_sources': [allowed[pair] for pair in sorted(referenced & set(allowed))],
            'semantic_support_reviewed': False}


async def execute(root, folder):
    plan = validate_plan(root, folder)
    grant_path = folder / 'authorization.json'
    grant = read(grant_path) if grant_path.exists() else {}
    if (grant.get('approved') is not True or grant.get('plan_id') != plan['id']
            or grant.get('plan_sha256') != digest(folder / 'plan.json')):
        raise ModelUnavailable('Matching new pilot budget approval missing; no model requests sent')
    s = configure(root, folder, plan)
    transport = RecordingTransport(folder / 'requests', (s.llm_key, s.embed_key))
    embedding = graph_embedding(s)
    embedding.transport = transport
    provider = Provider(s, llm_client=DeepSeekClient(s, transport=transport), embedding_client=embedding)
    provider.require()
    snapshot_folder = Path(root) / 'data/research_snapshots' / plan['spec']['snapshot']['id']
    snapshot = load_snapshot(snapshot_folder)
    source_rows = read(snapshot_folder / 'sources.json')
    sources = {row['chunk_id']: row for row in source_rows}
    text = TextBaseline(snapshot_folder / 'text')
    journal = Journal(folder)
    rag = None

    async def graph_retrieve(question):
        nonlocal rag
        if rag is None:
            from lightrag import LightRAG
            from lightrag.utils import EmbeddingFunc
            working = runtime_index(snapshot_folder, folder)
            rag = LightRAG(working_dir=str(working), workspace=snapshot['index_id'],
                           llm_model_func=provider.llm, llm_model_name=s.llm_model,
                           embedding_func=EmbeddingFunc(embedding_dim=s.embed_dim, max_token_size=8192,
                                                        func=provider.embed, model_name=s.embed_model, send_dimensions=False),
                           llm_model_max_async=1, embedding_func_max_async=1, max_parallel_insert=1,
                           enable_llm_cache=False, addon_params={'language': 'Chinese'})
            await rag.initialize_storages()
        from lightrag import QueryParam
        raw = await rag.aquery_data(question, QueryParam(mode='hybrid', top_k=10, chunk_top_k=8,
                                                        max_total_tokens=6000, enable_rerank=False))
        if raw.get('status') != 'success':
            raise ValueError('Official hybrid retrieval did not return success')
        chunks = raw.get('data', {}).get('chunks', [])
        if any(row.get('chunk_id') not in sources for row in chunks):
            raise ValueError('Official retrieval returned an untracked source')
        return {'citations': [sources[row['chunk_id']] for row in chunks], 'official_raw': raw}

    async def embed_one(value):
        return (await provider.embedding.embed([value]))[0].tolist()

    try:
        for question in plan['spec']['questions']:
            ident, content = question['id'], question['question']
            for method in plan['spec']['methods']:
                result_path = folder / 'results' / f'{ident}-{method}.json'
                if result_path.exists():
                    continue
                if method == 'lightrag':
                    retrieval = await journal.get(ident + '-graph', lambda: graph_retrieve(content))
                else:
                    vector = None
                    if method != 'bm25':
                        vector = np.asarray(await journal.get(ident + '-query-vector', lambda: embed_one(content)))
                    if method.startswith('hyde'):
                        hypothesis = await journal.get(ident + '-hypothesis', lambda: provider.llm(HYDE_TEMPLATE.format(question=content)))
                        hypothetical = np.asarray(await journal.get(ident + '-hypothesis-vector', lambda: embed_one(hypothesis)))
                        weight = {'hyde': 0.5, 'hyde_anchor': 0.75, 'hyde_hypothesis_only': 0}[method]
                        vector = weight * vector + (1 - weight) * hypothetical
                    citations = text.retrieve(content, 'bm25' if method == 'bm25' else 'bge', vector)
                    retrieval = {'citations': citations, 'method': method}
                answer = await journal.get(ident + '-' + method + '-answer',
                                           lambda: grounded_answer(content, retrieval, provider.llm))
                result = {'question_id': ident, 'method': method, 'answer': answer,
                          'retrieval': retrieval, 'metrics': draft_page_metrics(question, answer['citations']),
                          'citation_audit': citation_audit(answer),
                          'timing_basis': 'Shared query/hypothesis components are reused; not independent end-to-end latency.',
                          'completed_at': now(), 'run_type': 'exploratory_development', 'course_gold': False}
                write(result_path, result)
                print(json.dumps({'question': ident, 'method': method, 'status': 'saved'}, ensure_ascii=False), flush=True)
    finally:
        if rag is not None:
            await rag.finalize_storages()
        summarize(folder, provider)


def summarize(folder, provider=None):
    plan = read(folder / 'plan.json')
    records = [read(path) for path in sorted((folder / 'results').glob('*.json'))]
    methods = {}
    for method in plan['spec']['methods']:
        rows = [r for r in records if r['method'] == method]
        methods[method] = {'completed': len(rows), 'planned': len(plan['spec']['questions']),
                           'draft_page_hit_rate': sum(r['metrics']['draft_page_hit'] for r in rows) / len(rows) if rows else None,
                           'citation_identity_valid_answers': sum(r['citation_audit']['format_and_identity_valid'] for r in rows),
                           'draft_page_mean_coverage': float(np.mean([r['metrics']['draft_page_coverage'] for r in rows])) if rows else None}
    states = Counter(read(path)['status'] for path in (folder / 'tasks').glob('*.json'))
    report = {'id': plan['id'], 'checked_at': now(), 'planned_answers': plan['planned_answers'],
              'completed_answers': len(records), 'methods': methods, 'task_states': dict(states),
              'run_type': 'exploratory_development', 'human_gold': False, 'independent_test': False,
              'improvement_confirmed': None, 'formal_answer_accuracy': None,
              'note': 'Draft-source diagnostics only; semantic correctness and novelty require independent evaluation.'}
    if provider:
        report['llm_budget'] = provider.llm_client.ledger.status()
        report['embedding_budget'] = provider.embedding.token_budget.status()
    else:
        old = read(folder / 'summary.json') if (folder / 'summary.json').exists() else {}
        for key in ('llm_budget', 'embedding_budget'):
            if key in old:
                report[key] = old[key]
    write(folder / 'summary.json', report)
    write(ROOT / 'research/live_pilot/status.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('plan', 'authorize', 'run', 'status'))
    parser.add_argument('--id')
    parser.add_argument('--approval-note', default='')
    args = parser.parse_args()
    if args.command == 'plan':
        folder, plan = proposal()
        print(json.dumps({'id': plan['id'], 'folder': str(folder), 'questions': len(plan['spec']['questions']),
                          'planned_answers': plan['planned_answers'], 'caps': CAPS, 'approved': False}, ensure_ascii=False))
        return
    if not args.id or not all(c in '0123456789abcdef' for c in args.id) or len(args.id) != 24:
        parser.error('Exact 24-character pilot plan ID required')
    folder = ROOT / 'data/research_live_pilots' / args.id
    if args.command == 'authorize':
        grant = authorize(ROOT, folder, args.id, args.approval_note)
        print(json.dumps({'approved': True, 'plan_id': grant['plan_id']}))
    elif args.command == 'status':
        print(json.dumps(summarize(folder), ensure_ascii=False))
    else:
        with run_lock(folder):
            asyncio.run(execute(ROOT, folder))


if __name__ == '__main__':
    main()
