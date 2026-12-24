"""Independent real-model pilot: free freeze/prepare; budget grant required for run."""

import argparse
import asyncio
import copy
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import tiktoken

from backend.config import ROOT, Settings
from backend.embedding import ModelUnavailable
from backend.llm import DeepSeekClient
from backend.models import Provider
from backend.pilot import graph_embedding
from research.evidence_selector import bm25, normalize, select, title_groups
from research.evidence_selection_study import normalized
from research.hotpot_qa_core import (HYDE, QA_SYSTEM, ModelSession, QuestionGraph, cosine_ranking,
                                     official_metrics, pack_prompt, parse_answer, source_documents)
from research.lexical_study import source_components
from research.paper_protocol import content_hash
from research.public_benchmark import sha256, write_json as atomic_write_json
from research.stage5_experiments import RecordingTransport, run_lock

CODE = ('research/hotpot_model_pilot.py', 'research/hotpot_qa_core.py', 'research/evidence_selector.py',
        'research/evidence_selection_study.py', 'research/live_pilot.py', 'research/lexical_study.py',
        'research/paper_protocol.py', 'research/public_benchmark.py', 'research/stage5_experiments.py',
        'backend/llm.py', 'backend/embedding.py', 'backend/models.py', 'backend/budget.py', 'backend/pilot.py', 'backend/config.py')


def write_json(path, value):
    """Brief Windows reader/antivirus file locks must not stop a paid run."""
    for attempt in range(5):
        try:
            return atomic_write_json(path, value)
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.05 * (attempt + 1))


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def now():
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def freeze(root=ROOT):
    root = Path(root)
    config = read(root / 'research/configs/hotpot_model_pilot_v1.json')
    evaluator = read(root / 'research/hotpot_model_pilot/evaluator-source.json')
    source = root / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py'
    if sha256(source) != evaluator['sha256']:
        raise ValueError('Official answer evaluator differs from audited source')
    spec = {'config': config, 'code_sha256': {name: sha256(root / name) for name in CODE},
            'evaluator': evaluator, 'answer_system_sha256': content_hash(QA_SYSTEM),
            'hyde_template_sha256': content_hash(HYDE)}
    ident = content_hash(spec)[:24]
    folder = root / 'data/hotpot_model_pilots' / ident
    path = folder / 'protocol.json'
    protocol = read(path) if path.exists() else {'id': ident, 'spec': spec, 'frozen_at': now()}
    if protocol['spec'] != spec:
        raise ValueError('Protocol identity mismatch')
    write_json(path, protocol)
    write_json(root / 'research/hotpot_model_pilot/protocol.json', protocol)
    return folder, protocol


def prior_titles(root):
    prior = read(Path(root) / 'research/evidence_selection/status.json')
    folder = Path(root) / prior['relative_folder']
    titles, questions = set(), set()
    for path in sorted((folder / 'inputs').glob('*-pages/*.body.json')):
        for entry in read(path)['rows']:
            row = entry['row']
            titles.update(normalize(title) for title in row['context']['title'])
            questions.add(' '.join(row['question'].casefold().split()))
    return titles, questions


def prepare(root=ROOT):
    root = Path(root)
    folder, protocol = freeze(root)
    config = protocol['spec']['config']
    old_titles, old_questions = prior_titles(root)
    access = folder / 'source_access.json'
    if not access.exists():
        write_json(access, {'first_new_rows_access_attempt': now(), 'protocol_id': protocol['id'],
                           'range': config['new_validation_rows'], 'prior_exposed_range': [0, 2000]})
    records, source_files = [], []
    for offset in range(config['new_validation_rows']['start'], config['new_validation_rows']['stop'], 100):
        url = 'https://datasets-server.huggingface.co/rows?' + urlencode({'dataset': 'hotpotqa/hotpot_qa', 'config': 'distractor',
              'split': 'validation', 'offset': offset, 'length': 100})
        path = folder / 'inputs' / f'{offset}.json'
        metadata_path = path.with_suffix('.metadata.json')
        if not path.exists():
            for attempt in range(2):
                try:
                    with urlopen(Request(url, headers={'User-Agent': 'NLP-public-model-pilot/1'}), timeout=30) as response:
                        if response.headers.get('x-revision') != config['dataset_revision']:
                            raise ValueError('Public source revision changed')
                        body = response.read()
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(body)
                    write_json(metadata_path, {'url': url, 'revision': config['dataset_revision'], 'sha256': sha256(path), 'retrieved_at': now()})
                    break
                except OSError:
                    if attempt == 1:
                        raise
                    time.sleep(1)
        meta = read(metadata_path)
        if meta['sha256'] != sha256(path) or meta['revision'] != config['dataset_revision']:
            raise ValueError('Cached public source changed')
        payload = read(path)
        if payload.get('partial') or payload['num_rows_total'] != 7405 or any(row.get('truncated_cells') for row in payload['rows']):
            raise ValueError('Partial or truncated source rows')
        if [entry['row_idx'] for entry in payload['rows']] != list(range(offset, offset + 100)):
            raise ValueError('Public source row offsets missing')
        records.extend(entry['row'] for entry in payload['rows'])
        source_files.append({'name': path.name, **meta})
        print(json.dumps({'source_received': len(records), 'model_calls': 0}), flush=True)
    encoder = tiktoken.get_encoding('cl100k_base')
    exclusions, eligible = [], []
    for row in records:
        clean = normalized(row)
        reason = ('previously_seen_candidate_title' if any(normalize(doc['title']) in old_titles for doc in clean['documents'])
                  else 'identical_old_question' if ' '.join(clean['question'].casefold().split()) in old_questions
                  else 'paragraph_over_prespecified_cap' if any(len(encoder.encode(doc['title'] + '\n' + doc['text'], disallowed_special=())) > config['sampling']['max_paragraph_tokens'] for doc in clean['documents']) else None)
        if reason:
            exclusions.append({'id': row['id'], 'reason': reason})
        else:
            eligible.append((clean, row))
    selected = []
    for kind, count in (('bridge', config['sampling']['bridge']), ('comparison', config['sampling']['comparison'])):
        candidates = sorted((pair for pair in eligible if pair[0]['type'] == kind),
                            key=lambda pair: hashlib.sha256((config['sampling']['seed'] + pair[0]['id']).encode()).hexdigest())
        if len(candidates) < count:
            raise ValueError('Insufficient structurally eligible independent questions')
        selected.extend(candidates[:count])
    questions = [{key: clean[key] for key in ('id', 'question', 'type', 'level', 'documents')} for clean, _ in selected]
    references = {clean['id']: {'answer': raw['answer'], 'supporting_facts': clean['supporting_facts'],
                              'gold_documents': clean['gold_documents']} for clean, raw in selected}
    write_json(folder / 'questions.json', questions)
    write_json(folder / 'references.json', references)
    write_json(folder / 'exclusions.json', exclusions)
    base = Settings(root=root)
    if base.llm_missing or base.embedding_missing:
        raise ValueError('Local model configuration incomplete')
    binding = {'protocol_id': protocol['id'], 'protocol_sha256': sha256(folder / 'protocol.json'),
               'questions_sha256': sha256(folder / 'questions.json'), 'references_sha256': sha256(folder / 'references.json'),
               'sources': source_files, 'llm_model': base.llm_model, 'llm_url': base.llm_url, 'llm_revision': base.llm_revision,
               'embedding': base.embedding_spec, 'caps': config['caps']}
    plan = {'id': protocol['id'], 'binding': binding, 'plan_hash': content_hash(binding)[:24], 'approved': False,
            'questions': len(questions), 'question_types': dict(Counter(q['type'] for q in questions)),
            'planned_answers': len(questions) * len(config['methods']), 'methods': config['methods'],
            'corpus_paragraphs': sum(len(q['documents']) for q in questions),
            'estimated_peak_cost_usd': config['estimated_peak_cost_usd'], 'estimated_llm_requests': config['estimated_llm_requests'],
            'config': config}
    if (folder / 'plan.json').exists() and read(folder / 'plan.json') != plan:
        raise ValueError('Existing concrete plan changed')
    write_json(folder / 'plan.json', plan)
    write_json(root / 'research/hotpot_model_pilot/plan.json', plan)
    return folder, plan


def validate(root, folder):
    protocol, plan = read(folder / 'protocol.json'), read(folder / 'plan.json')
    if content_hash(protocol['spec'])[:24] != protocol['id'] or content_hash(plan['binding'])[:24] != plan['plan_hash']:
        raise ValueError('Plan/protocol hash mismatch')
    if (plan['id'] != protocol['id'] or plan['binding']['protocol_id'] != protocol['id']
            or plan['config'] != protocol['spec']['config'] or plan['binding']['caps'] != plan['config']['caps']
            or plan['methods'] != plan['config']['methods']):
        raise ValueError('Approved scope, methods or caps differ from frozen protocol')
    amendment_path = folder / 'code_amendment.json'
    amendment = read(amendment_path) if amendment_path.exists() else {}
    if amendment and (amendment.get('plan_hash') != plan['plan_hash'] or amendment.get('plan_sha256') != sha256(folder / 'plan.json')
                      or amendment.get('scope_unchanged') is not True or amendment.get('budget_unchanged') is not True or not amendment.get('reason')):
        raise ValueError('Invalid engineering amendment')
    for name, digest in protocol['spec']['code_sha256'].items():
        actual = sha256(Path(root) / name)
        if actual != digest and amendment.get('files', {}).get(name) != {'original': digest, 'current': actual}:
            raise ValueError('Code changed after plan: ' + name)
    for name, field in (('protocol.json', 'protocol_sha256'), ('questions.json', 'questions_sha256'), ('references.json', 'references_sha256')):
        if sha256(folder / name) != plan['binding'][field]:
            raise ValueError('Frozen input changed: ' + name)
    evaluator = Path(root) / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py'
    if sha256(evaluator) != protocol['spec']['evaluator']['sha256']:
        raise ValueError('Official evaluator changed after plan')
    for source in plan['binding']['sources']:
        if sha256(folder / 'inputs' / source['name']) != source['sha256']:
            raise ValueError('Raw public source changed')
    return protocol, plan


def configure(root, folder, plan):
    s = copy.copy(Settings(root=Path(root)))
    binding, config = plan['binding'], plan['config']
    if s.llm_model != binding['llm_model'] or s.llm_url != binding['llm_url'] or s.llm_revision != binding['llm_revision'] or s.embedding_spec != binding['embedding']:
        raise ValueError('Provider configuration changed')
    s.data_dir = folder / 'model_state'
    s.data_dir.mkdir(parents=True, exist_ok=True)
    s.enabled = s.embed_enabled = s.kg_embedding_enabled = True
    s.max_calls, s.llm_input_cap, s.llm_output_cap, s.llm_usd_cap = (config['caps'][key] for key in ('llm_requests', 'input_tokens', 'output_tokens', 'usd'))
    s.embed_max_calls = s.kg_embedding_max_calls = config['caps']['embedding_requests']
    s.kg_embedding_token_cap = config['caps']['embedding_tokens']
    s.llm_input_price, s.llm_output_price, s.llm_cache_price = (config['price_peak_per_million'][key] for key in ('input', 'output', 'cache_hit'))
    s.embed_price = 0
    s.embed_batch_size = 32
    s.embed_concurrency = 1
    s.llm_retries = s.embed_max_retries = 1
    s.embed_interval = s.llm_interval = 1
    s.llm_max_output = config['generation']['max_output_tokens']
    s.llm_budget_id, s.embed_budget_id = 'hotpot-' + plan['id'], 'hotpot-bge-' + plan['id']
    s.kg_embedding_budget_id = s.embed_budget_id
    s.kg_scope = {'kind': 'public_hotpot', 'pages': [], 'dataset_revision': config['dataset_revision'], 'plan_hash': plan['plan_hash']}
    s.llm_authorization = folder / 'authorization.json'
    return s


def authorize(root, folder, plan_hash, note):
    _, plan = validate(root, folder)
    if plan_hash != plan['plan_hash'] or not note.strip():
        raise ValueError('Exact concrete plan and budget approval required')
    s = configure(root, folder, plan)
    llm = DeepSeekClient(s)
    grant = {'approved': True, 'plan_hash': plan_hash, 'plan_sha256': sha256(folder / 'plan.json'), 'approved_at': now(),
             'approval_note': note, 'index_id': s.index_id, 'llm_spec': s.llm_spec, 'llm_caps': llm.ledger.caps}
    write_json(s.llm_authorization, grant)
    return grant


async def execute(root, folder):
    _, plan = validate(root, folder)
    grant = read(folder / 'authorization.json') if (folder / 'authorization.json').exists() else {}
    if grant.get('approved') is not True or grant.get('plan_hash') != plan['plan_hash'] or grant.get('plan_sha256') != sha256(folder / 'plan.json'):
        raise ModelUnavailable('New matching public-model budget approval missing; no requests sent')
    s = configure(root, folder, plan)
    transport = RecordingTransport(folder / 'requests', (s.llm_key, s.embed_key))
    embedding = graph_embedding(s)
    embedding.transport = transport
    provider = Provider(s, llm_client=DeepSeekClient(s, transport=transport), embedding_client=embedding)
    provider.require()
    session = ModelSession(provider, folder)
    try:
        for question in read(folder / 'questions.json'):
            ident, text = question['id'], question['question']
            if all((folder / 'results' / f'{ident}-{method}.json').exists() for method in plan['methods']):
                continue
            documents = source_documents(question['documents'])
            graph = QuestionGraph(folder / 'graphs' / ident, ident, documents, session)
            try:
                graph_failure_path = folder / 'failed_graphs' / (ident + '.json')
                graph_failure = read(graph_failure_path) if graph_failure_path.exists() else None
                if graph_failure:
                    if graph_failure.get('plan_hash') != plan['plan_hash'] or graph_failure.get('retry_permitted') is not False:
                        raise ValueError('Invalid terminal graph-failure receipt')
                    graph_state = {'status': 'failed', 'receipt': graph_failure}
                    retrieval = {'ranked_sources': [], 'data': {}, 'terminal_graph_failure': graph_failure}
                else:
                    graph_state = await graph.build()
                    retrieval = await session.journal.get(ident + '-hybrid', lambda: graph.retrieve(text))
                vectors = await session.embed([doc['content'] for doc in documents])
                query_vector = (await session.embed([text]))[0]
                hypothesis = await session.llm(HYDE.format(question=text))
                hypothetical_vector = (await session.embed([hypothesis]))[0]
                bge = cosine_ranking(vectors, query_vector, documents)
                hyde = cosine_ranking(vectors, (query_vector + hypothetical_vector) / 2, documents)
                lexical, _ = bm25(text, documents, title_weight=3)
                official = retrieval['ranked_sources']
                full_ranking = list(dict.fromkeys(official + lexical))
                augmented, trace = select(text, full_ranking, title_groups(documents), limit=2, documents=documents, bridge=True)
                ranks = {'title_bm25': lexical, 'bge': bge, 'hyde': hyde, 'lightrag_text': official,
                         'lightrag_full': official, 'lightrag_provenance': augmented, 'full_context_control': lexical}
                write_json(folder / 'retrievals' / f'{ident}.json', {'graph': retrieval, 'graph_state': graph_state,
                           'ranks': ranks, 'selector_trace': trace, 'hypothesis': hypothesis})
                for method in plan['methods']:
                    path = folder / 'results' / f'{ident}-{method}.json'
                    if path.exists():
                        continue
                    data = retrieval['data'] if method in ('lightrag_full', 'lightrag_provenance') else {}
                    prompt, packed = pack_prompt(text, documents, ranks[method], data, graph.sources,
                                                 limit=len(documents) if method == 'full_context_control' else 2)
                    if graph_failure and method in ('lightrag_text', 'lightrag_full', 'lightrag_provenance'):
                        _, packed = pack_prompt(text, documents, [], {}, graph.sources)
                        write_json(path, {'question_id': ident, 'type': question['type'], 'method': method,
                                          'parsed': None, 'parse_error': None, 'raw_answer': '',
                                          'execution_error': graph_failure['reason'], 'evidence': packed,
                                          'outcome': 'failed_graph_construction', 'model_answer_requested': False,
                                          'completed_at': now(), 'failure_receipt_sha256': sha256(graph_failure_path)})
                        print(json.dumps({'question': ident, 'method': method, 'recorded_failure': graph_failure['reason']}), flush=True)
                        continue
                    output = await session.llm(prompt, QA_SYSTEM)
                    parsed, error = None, None
                    try:
                        parsed = parse_answer(output, packed['visible_source_ids'])
                    except (ValueError, TypeError) as exc:
                        error = str(exc)
                    write_json(path, {'question_id': ident, 'type': question['type'], 'method': method,
                                      'parsed': parsed, 'parse_error': error, 'raw_answer': output,
                                      'evidence': packed, 'prompt_sha256': content_hash(prompt), 'completed_at': now(),
                                      'shared_component_caching': True})
                    print(json.dumps({'question': ident, 'method': method, 'saved': True, 'parse_error': error}), flush=True)
            finally:
                await graph.close()
            summarize(root, folder, provider)
    finally:
        summarize(root, folder, provider)


def summarize(root, folder, provider=None):
    protocol, plan = validate(root, folder)
    reference = read(folder / 'references.json')
    scores = official_metrics(Path(root) / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py', protocol['spec']['evaluator']['sha256'])
    rows = [read(path) for path in sorted((folder / 'results').glob('*.json'))]
    for row in rows:
        gold = reference[row['question_id']]
        answer = row['parsed']['answer'] if row['parsed'] else ''
        row['answer_em'] = float(scores['exact_match_score'](answer, gold['answer']))
        row['answer_f1'] = float(scores['f1_score'](answer, gold['answer'])[0])
        row['selected_support_recall'] = len(set(row['evidence']['selected_paragraphs']) & set(gold['gold_documents'])) / len(gold['gold_documents'])
    methods = {}
    for method in plan['methods']:
        part = [row for row in rows if row['method'] == method]
        methods[method] = {'completed': len(part), 'planned': plan['questions'],
                           'successful_answer_records': sum(not r.get('execution_error') for r in part),
                           'execution_failures': sum(bool(r.get('execution_error')) for r in part),
                           'answer_em': float(np.mean([r['answer_em'] for r in part])) if part else None,
                           'answer_f1': float(np.mean([r['answer_f1'] for r in part])) if part else None,
                           'supporting_paragraph_recall': float(np.mean([r['selected_support_recall'] for r in part])) if part else None,
                           'parse_errors': sum(r['parse_error'] is not None for r in part)}
    primary = plan['config']['primary']
    pairs = []
    by_id = {(row['question_id'], row['method']): row for row in rows}
    for question in read(folder / 'questions.json'):
        if question['type'] != primary['subset']:
            continue
        a, b = by_id.get((question['id'], primary['candidate'])), by_id.get((question['id'], primary['comparator']))
        if a and b:
            pairs.append({'id': question['id'], 'domain': 'hotpot', 'gold_documents': reference[question['id']]['gold_documents'],
                          'difference': a['answer_em'] - b['answer_em']})
    groups = source_components(pairs)
    ci = None
    if len(groups) >= 2:
        values = np.asarray([sum(pairs[i]['difference'] for i in group) for group in groups])
        sizes = np.asarray([len(group) for group in groups])
        draw = np.random.default_rng(20261106).integers(0, len(groups), size=(5000, len(groups)))
        ci = np.quantile(values[draw].sum(axis=1) / sizes[draw].sum(axis=1), [.025, .975]).tolist()
    report = {'id': plan['id'], 'plan_hash': plan['plan_hash'], 'checked_at': now(), 'kind': 'public_annotated_model_transfer_pilot',
              'planned_answers': plan['planned_answers'], 'completed_answers': len(rows), 'complete': len(rows) == plan['planned_answers'],
              'successful_answer_records': sum(not r.get('execution_error') for r in rows),
              'execution_failures': sum(bool(r.get('execution_error')) for r in rows),
              'methods': methods, 'primary': {'candidate': primary['candidate'], 'comparator': primary['comparator'], 'subset': primary['subset'],
              'completed_pairs': len(pairs), 'planned_pairs': plan['question_types']['bridge'],
              'mean_em_difference': float(np.mean([pair['difference'] for pair in pairs])) if pairs else None, 'cluster_ci95': ci,
              'wins': sum(p['difference'] > 0 for p in pairs), 'ties': sum(p['difference'] == 0 for p in pairs), 'losses': sum(p['difference'] < 0 for p in pairs)},
              'course_gold': False, 'original_paper_reproduction_complete': False,
              'positive_result_guaranteed': False, 'shared_caching': 'Identical prompts/vectors reused; costs and latency are amortized.'}
    if provider:
        report['llm_budget'] = provider.llm_client.ledger.status()
        report['embedding_budget'] = provider.embedding.token_budget.status()
    write_json(folder / 'summary.json', report)
    write_json(Path(root) / 'research/hotpot_model_pilot/status.json', report)
    write_json(folder / 'scored_answers.json', rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'prepare', 'authorize', 'run', 'status'))
    parser.add_argument('--id')
    parser.add_argument('--plan-hash')
    parser.add_argument('--approval-note', default='')
    args = parser.parse_args()
    if args.command == 'freeze':
        folder, protocol = freeze()
        print(json.dumps({'id': protocol['id'], 'folder': str(folder), 'model_calls': 0}))
        return
    if args.command == 'prepare':
        folder, plan = prepare()
        print(json.dumps({key: plan[key] for key in ('id', 'plan_hash', 'questions', 'question_types', 'planned_answers', 'corpus_paragraphs')}, ensure_ascii=False))
        return
    if not args.id or len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
        parser.error('Exact pilot ID required')
    folder = ROOT / 'data/hotpot_model_pilots' / args.id
    if args.command == 'authorize':
        grant = authorize(ROOT, folder, args.plan_hash, args.approval_note)
        print(json.dumps({'approved': True, 'plan_hash': grant['plan_hash']}))
    elif args.command == 'status':
        print(json.dumps(summarize(ROOT, folder), ensure_ascii=False))
    else:
        with run_lock(folder):
            asyncio.run(execute(ROOT, folder))


if __name__ == '__main__':
    main()
