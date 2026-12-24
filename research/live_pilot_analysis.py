"""Reconcile saved real responses and paired draft-source diagnostics; no API calls."""

import argparse
import csv
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tiktoken

from backend.config import ROOT
from backend.parsing import digest
from backend.source_citations import audit_sources
from backend.text_baseline import rrf
from research.stage5_experiments import write


def read(path):
    return json.loads(path.read_text('utf-8'))


def pages(question):
    return {(ev['document_id'], ev['page']) for ev in question['gold_evidence']}


def cluster_difference(questions, rows, candidate='hyde_anchor', comparator='hyde', draws=5000, seed=20261105):
    indexed = {(row['question_id'], row['method']): row for row in rows}
    complete = [q for q in questions if (q['id'], candidate) in indexed and (q['id'], comparator) in indexed]
    differences = {q['id']: indexed[(q['id'], candidate)]['metrics']['draft_page_coverage']
                   - indexed[(q['id'], comparator)]['metrics']['draft_page_coverage'] for q in complete}
    groups = []
    for q in complete:
        matched = [group for group in groups if any(pages(q) & pages(other) for other in group)]
        combined = [q] + [other for group in matched for other in group]
        groups = [group for group in groups if group not in matched] + [combined]
    interval = None
    if len(groups) >= 2:
        rng = np.random.default_rng(seed)
        sums = np.asarray([sum(differences[q['id']] for q in group) for group in groups])
        sizes = np.asarray([len(group) for group in groups])
        samples = rng.integers(0, len(groups), size=(draws, len(groups)))
        estimates = sums[samples].sum(axis=1) / sizes[samples].sum(axis=1)
        interval = np.quantile(estimates, [0.025, 0.975]).tolist()
    return {'candidate': candidate, 'comparator': comparator, 'metric': 'draft_source_page_coverage',
            'planned_pairs': len(questions), 'completed_pairs': len(complete),
            'mean_difference': float(np.mean(list(differences.values()))) if differences else None,
            'cluster_bootstrap_ci95': interval, 'cluster_unit': 'connected components sharing a draft evidence page',
            'clusters': len(groups), 'draws': draws, 'seed': seed,
            'wins': sum(value > 0 for value in differences.values()), 'ties': sum(value == 0 for value in differences.values()),
            'losses': sum(value < 0 for value in differences.values()), 'per_question_difference': differences,
            'independent_test': False, 'human_gold': False, 'algorithm_improvement_confirmed': False}


def usage(records):
    parts = {'llm': [], 'embedding': []}
    errors = []
    for path, record in records:
        response = record.get('response_json', {})
        if not isinstance(response, dict):
            errors.append(path.name)
            continue
        kind = 'llm' if record.get('request_json', {}).get('model') == 'deepseek-flash' else 'embedding'
        value = response.get('usage')
        if record.get('status_code') != 200 or not isinstance(value, dict):
            errors.append(path.name)
            continue
        input_tokens = value.get('prompt_tokens', value.get('total_tokens'))
        output_tokens = value.get('completion_tokens', 0) if kind == 'llm' else 0
        entry = {'record_sha256': digest(path), 'input_tokens': input_tokens, 'output_tokens': output_tokens,
                 'response_model': response.get('model'), 'system_fingerprint': response.get('system_fingerprint')}
        if kind == 'llm':
            hit = value.get('prompt_cache_hit_tokens', 0)
            miss = value.get('prompt_cache_miss_tokens', input_tokens)
            if hit + miss != input_tokens:
                raise ValueError('Invalid provider cache-usage totals')
            peak = (hit * .006 + miss * .30 + output_tokens * 1.20) / 1e6
            when = datetime.fromisoformat(record['started_at']).astimezone(timezone.utc)
            # All current pilot requests lie outside both peak windows. No holiday
            # calendar assumption is required outside those windows.
            outside_peak_windows = not (1 <= when.hour < 4 or 6 <= when.hour < 10)
            entry.update(prompt_cache_hit_tokens=hit, prompt_cache_miss_tokens=miss,
                         estimated_peak_upper_usd=peak,
                         estimated_time_rate_usd=peak / 2 if outside_peak_windows or when.weekday() >= 5 else None)
        parts[kind].append(entry)
    report = {}
    for kind, values in parts.items():
        report[kind] = {'requests': len(values), 'input_tokens': sum(v['input_tokens'] for v in values),
                        'output_tokens': sum(v['output_tokens'] for v in values),
                        'response_models': dict(Counter(v['response_model'] for v in values))}
        if kind == 'llm':
            report[kind].update(estimated_peak_upper_usd=sum(v['estimated_peak_upper_usd'] for v in values),
                                estimated_time_rate_usd=sum(v['estimated_time_rate_usd'] for v in values)
                                if all(v['estimated_time_rate_usd'] is not None for v in values) else None,
                                system_fingerprints=sorted({v['system_fingerprint'] for v in values if v['system_fingerprint']}))
    report.update(unresolved_response_records=errors,
                  transport_error_records=[path.name for path, record in records if record.get('error')],
                  raw_records=len(records), invoice_obtained=False)
    return report


def evidence_repair(questions, rows):
    """Post-hoc source reranking only. Reuse real saved ranks; generate no answers."""
    indexed = {(row['question_id'], row['method']): row for row in rows}
    encoder = tiktoken.get_encoding('cl100k_base')

    def pack(candidates):
        selected, parts = [], []
        for source in candidates[:8]:
            part = f"[SOURCE document={source['document_id']} chunk={source['chunk_id']}]\n{source['text']}"
            if len(encoder.encode('\n\n'.join(parts + [part]), disallowed_special=())) <= 6000:
                selected.append(source)
                parts.append(part)
        return selected

    variants = {'graph_bge_rrf': [], 'graph_hyde_rrf': []}
    for question in questions:
        ident = question['id']
        if any((ident, method) not in indexed for method in ('bge', 'hyde', 'lightrag')):
            continue
        for method in ('bge', 'hyde', 'lightrag'):
            row = indexed[(ident, method)]
            assert [c['chunk_id'] for c in pack(row['retrieval']['citations'])] == [c['chunk_id'] for c in row['answer']['citations']], 'Packing replay differs'
        graph = indexed[(ident, 'lightrag')]['retrieval']['citations']
        for name, method in [('graph_bge_rrf', 'bge'), ('graph_hyde_rrf', 'hyde')]:
            dense = indexed[(ident, method)]['retrieval']['citations']
            by_id = {row['chunk_id']: row for row in graph + dense}
            order = rrf([row['chunk_id'] for row in graph], [row['chunk_id'] for row in dense])
            delivered = {(row['document_id'], page) for row in pack([by_id[key] for key in order])
                         for page in range(row['page_start'], row['page_end'] + 1)}
            variants[name].append({'question_id': ident, 'draft_page_coverage': len(pages(question) & delivered) / len(pages(question))})
    return {'stage': 'post_hoc_development_only_after_observing_errors', 'new_model_requests': 0,
            'new_answers_generated': 0, 'novel_method_claimed': False, 'independent_validation': False,
            'parameters': {'rrf_k': 60, 'weights': [0.5, 0.5], 'chunks': 8, 'context_tokens': 6000},
            'variants': {name: {'completed': len(values), 'draft_page_mean_coverage': float(np.mean([r['draft_page_coverage'] for r in values])) if values else None,
                                'per_question': values} for name, values in variants.items()},
            'note': 'Existing RRF as an error-repair candidate. Graph ranks and dense ranks have different candidate pools. All controls, including stronger standalone HyDE, remain reported; no production integration or claimed answer-quality gain.'}


def analyze(root, folder):
    plan = read(folder / 'plan.json')
    questions = plan['spec']['questions']
    rows = [read(path) for path in sorted((folder / 'results').glob('*.json'))]
    responses = [(path, read(path)) for path in sorted((folder / 'requests').glob('*.json'))]
    snapshot = Path(root) / 'data/research_snapshots' / plan['spec']['snapshot']['id']
    sources = read(snapshot / 'sources.json')
    by_page = {(row['document_id'], page): row['text'] for row in sources
               for page in range(row['page_start'], row['page_end'] + 1)}
    def compact(text):
        return re.sub(r'\s+', '', text)
    evidence_checks = [{'question_id': q['id'], 'document_id': ev['document_id'], 'page': ev['page'],
                        'draft_quote_found_after_whitespace_normalization': compact(ev['quote']) in compact(by_page[(ev['document_id'], ev['page'])])}
                       for q in questions for ev in q['gold_evidence']]
    methods = {}
    resolved_citations = {(row['question_id'], row['method']): audit_sources(row['answer']['answer'], row['answer']['citations'])
                          for row in rows}
    for method in plan['spec']['methods']:
        values = [row for row in rows if row['method'] == method]
        methods[method] = {'completed': len(values), 'planned': len(questions),
                           'draft_page_hit_rate': float(np.mean([r['metrics']['draft_page_hit'] for r in values])) if values else None,
                           'draft_page_mean_coverage': float(np.mean([r['metrics']['draft_page_coverage'] for r in values])) if values else None,
                           'all_draft_pages_delivered': sum(r['metrics']['draft_page_coverage'] == 1 for r in values),
                           'citation_identity_valid': sum(r['citation_audit']['format_and_identity_valid'] for r in values),
                           'resolved_source_identity_valid': sum(resolved_citations[(r['question_id'], r['method'])]['valid_source_identity'] for r in values),
                           'unknown_citation_markers': sum(len(r['citation_audit']['unknown_markers']) for r in values)}
    comparisons = [cluster_difference(questions, rows, candidate, comparator)
                   for candidate, comparator in [('hyde_anchor', 'hyde'), ('hyde', 'bge'),
                                                 ('hyde_hypothesis_only', 'hyde'), ('lightrag', 'bge')]]
    cases = [{'question_id': q['id'], 'question': q['question'], 'draft_pages': sorted(pages(q)),
              'method_metrics': {r['method']: r['metrics'] for r in rows if r['question_id'] == q['id']},
              'missing_or_invalid_citations': [r['method'] for r in rows if r['question_id'] == q['id']
                                              and not r['citation_audit']['format_and_identity_valid']]}
             for q in questions]
    known_chunks = {source['chunk_id'] for source in sources}
    graph_checks = []
    for row in rows:
        if row['method'] != 'lightrag':
            continue
        data = row['retrieval']['official_raw']['data']
        ids = {ident for item in data.get('entities', []) + data.get('relationships', [])
               for ident in item.get('source_id', '').split('<SEP>') if ident}
        graph_checks.append({'question_id': row['question_id'], 'entities': len(data.get('entities', [])),
                             'relations': len(data.get('relationships', [])), 'source_chunk_ids': len(ids),
                             'unknown_source_chunk_ids': sorted(ids - known_chunks)})
    report = {'plan_id': plan['id'], 'checked_at': datetime.now(timezone.utc).isoformat(),
              'planned_answers': plan['planned_answers'], 'saved_answers': len(rows),
              'complete': len(rows) == plan['planned_answers'], 'run_type': 'exploratory_development',
              'scope': {'snapshot': plan['spec']['snapshot'], 'pages': 40, 'questions': len(questions)},
              'methods': methods, 'paired_comparisons': comparisons, 'usage': usage(responses),
              'draft_evidence_checks': evidence_checks, 'cases': cases,
              'official_hybrid_graph_evidence': graph_checks,
              'posthoc_evidence_repair': evidence_repair(questions, rows),
              'citation_format_reconciliation': {
                  'strict_chunk_marker_valid_answers': sum(r['citation_audit']['format_and_identity_valid'] for r in rows),
                  'resolved_chunk_or_page_marker_valid_answers': sum(r['valid_source_identity'] for r in resolved_citations.values()),
                  'invalid_source_markers': sum(len(r['invalid_source_markers']) for r in resolved_citations.values()),
                  'note': 'Original raw answers and strict checks preserved; legacy physical-page markers are resolved only within delivered evidence.'},
              'formal_gold': False, 'independent_test': False, 'algorithm_improvement_confirmed': False,
              'answer_accuracy': None, 'semantic_faithfulness': None,
              'fairness': 'Same frozen chunks/vectors, generator/prompt, original question and 6000-token/8-chunk source budget. HyDE variants share generated hypotheses; latency/cost are amortized, not independent per-method measurements.',
              'paper_scope': 'Course-domain retrieval-mechanism pilot. Not the original 500-question experiment or full official LightRAG synthesis.',
              'code_amendment': read(folder / 'code_amendment.json') if (folder / 'code_amendment.json').exists() else None,
              'analyzer_sha256': digest(Path(__file__)),
              'citation_resolver_sha256': digest(Path(root) / 'backend/source_citations.py')}
    write(folder / 'analysis.json', report)
    write(Path(root) / 'research/live_pilot/analysis.json', report)
    with (folder / 'per_question.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['question_id', 'method', 'draft_page_hit', 'draft_page_coverage', 'citation_identity_valid'])
        writer.writeheader()
        writer.writerows({'question_id': row['question_id'], 'method': row['method'],
                         'draft_page_hit': row['metrics']['draft_page_hit'], 'draft_page_coverage': row['metrics']['draft_page_coverage'],
                         'citation_identity_valid': row['citation_audit']['format_and_identity_valid']} for row in rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if not re.fullmatch('[0-9a-f]{24}', args.id):
        parser.error('Exact pilot ID required')
    result = analyze(ROOT, ROOT / 'data/research_live_pilots' / args.id)
    print(json.dumps({key: result[key] for key in ('plan_id', 'complete', 'saved_answers', 'methods', 'paired_comparisons', 'usage')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
