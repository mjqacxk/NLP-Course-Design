"""Analyze saved public-model answers, fixed primary endpoint and API receipts only."""

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from backend.config import ROOT
from research.hotpot_model_pilot import validate
from research.hotpot_qa_core import QA_SYSTEM, official_metrics
from research.lexical_study import source_components
from research.live_pilot_analysis import usage
from research.public_benchmark import sha256, write_json


def read(path):
    return json.loads(path.read_text('utf-8'))


def raw_json_answer(text):
    raw = text.strip()
    if raw.startswith('```json') and raw.endswith('```'):
        raw = raw[7:-3].strip()
    try:
        value = json.loads(raw)
        return value['answer'] if isinstance(value, dict) and isinstance(value.get('answer'), str) else ''
    except (ValueError, TypeError):
        return ''


def paired(rows, questions, references, candidate, comparator, *, subset=None, metric='answer_em'):
    indexed = {(row['question_id'], row['method']): row for row in rows}
    planned = [q for q in questions if subset in (None, 'all') or q['type'] == subset]
    complete = [q for q in planned if (q['id'], candidate) in indexed and (q['id'], comparator) in indexed]
    records = [{'id': q['id'], 'domain': 'hotpot', 'gold_documents': references[q['id']]['gold_documents'],
                'difference': indexed[(q['id'], candidate)][metric] - indexed[(q['id'], comparator)][metric]} for q in complete]
    groups = source_components(records)
    ci = None
    if len(groups) >= 2:
        sums = np.asarray([sum(records[i]['difference'] for i in group) for group in groups])
        sizes = np.asarray([len(group) for group in groups])
        samples = np.random.default_rng(20261106).integers(0, len(groups), (5000, len(groups)))
        ci = np.quantile(sums[samples].sum(axis=1) / sizes[samples].sum(axis=1), [.025, .975]).tolist()
    return {'candidate': candidate, 'comparator': comparator, 'subset': subset or 'all', 'metric': metric,
            'planned_pairs': len(planned), 'complete_pairs': len(complete), 'clusters': len(groups),
            'mean_difference': float(np.mean([r['difference'] for r in records])) if records else None,
            'cluster_ci95': ci, 'wins': sum(r['difference'] > 0 for r in records),
            'ties': sum(r['difference'] == 0 for r in records), 'losses': sum(r['difference'] < 0 for r in records),
            'per_question': records, 'draws': 5000, 'seed': 20261106}


def stage(record):
    messages = record.get('request_json', {}).get('messages', [])
    if not messages:
        return 'embedding'
    if any(m.get('content') == QA_SYSTEM for m in messages):
        return 'answer'
    if any(m.get('role') == 'system' and '<|COMPLETE|>' in m.get('content', '') and '<|#|>' in m.get('content', '') for m in messages):
        return 'entity_relation_extraction'
    text = '\n'.join(m.get('content', '') for m in messages)
    if 'synthesize a list of descriptions' in text:
        return 'entity_relation_summary'
    if 'high_level_keywords' in text and 'low_level_keywords' in text:
        return 'query_keywords'
    if 'Please write a passage to answer the question.' in text:
        return 'hyde_hypothesis'
    return 'other_llm'


def analyze(root, folder):
    root, folder = Path(root), Path(folder)
    protocol, plan = validate(root, folder)
    questions = read(folder / 'questions.json')
    references = read(folder / 'references.json')
    question_map = {row['id']: row for row in questions}
    score = official_metrics(root / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py', protocol['spec']['evaluator']['sha256'])
    rows = [read(path) for path in sorted((folder / 'results').glob('*.json'))]
    for row in rows:
        reference = references[row['question_id']]
        strict_answer = row['parsed']['answer'] if row['parsed'] else ''
        raw_answer = raw_json_answer(row['raw_answer'])
        row['answer_em'] = float(score['exact_match_score'](strict_answer, reference['answer']))
        row['answer_f1'] = float(score['f1_score'](strict_answer, reference['answer'])[0])
        row['citation_independent_em'] = float(score['exact_match_score'](raw_answer, reference['answer']))
        row['citation_independent_f1'] = float(score['f1_score'](raw_answer, reference['answer'])[0])
        source_ids = {'S' + str(i): doc['id'] for i, doc in enumerate(question_map[row['question_id']]['documents'])}
        gold_sources = set(reference['gold_documents'])
        selected_sources = set(row['evidence']['selected_paragraphs'])
        visible_sources = {source_ids[key] for key in row['evidence']['visible_source_ids'] if key in source_ids}
        cited_sources = {source_ids[key] for key in (row['parsed']['citations'] if row['parsed'] else []) if key in source_ids}
        row['selected_paragraph_recall'] = len(selected_sources & gold_sources) / len(gold_sources)
        row['visible_provenance_recall'] = len(visible_sources & gold_sources) / len(gold_sources)
        row['cited_support_title_recall'] = len(cited_sources & gold_sources) / len(gold_sources)
        row['nonempty_valid_citations'] = bool(row['parsed'] and row['parsed']['citations'])
    tables = {}
    for subset in ('all', 'bridge', 'comparison'):
        tables[subset] = {}
        for method in plan['methods']:
            values = [r for r in rows if r['method'] == method and (subset == 'all' or r['type'] == subset)]
            tables[subset][method] = {'completed': len(values), 'planned': sum(subset == 'all' or q['type'] == subset for q in questions),
                **{metric: float(np.mean([r[metric] for r in values])) if values else None for metric in ('answer_em', 'answer_f1', 'citation_independent_em', 'citation_independent_f1',
                                                                                                        'selected_paragraph_recall', 'visible_provenance_recall', 'cited_support_title_recall')},
                'answers_with_nonempty_valid_citations': sum(r['nonempty_valid_citations'] for r in values),
                'answers_without_visible_sources': sum(not r['evidence']['visible_source_ids'] for r in values),
                'execution_failures': sum(bool(r.get('execution_error')) for r in values),
                'parse_or_citation_failures': sum(r['parse_error'] is not None for r in values)}
    primary = plan['config']['primary']
    comparison = paired(rows, questions, references, primary['candidate'], primary['comparator'], subset=primary['subset'])
    complete = len(rows) == plan['planned_answers']
    responses = [(path, read(path)) for path in sorted((folder / 'requests').glob('*.json'))]
    model_usage = usage(responses)
    stage_counts = Counter(stage(record) for _, record in responses)
    graph_states = [read(path) for path in sorted((folder / 'graphs').glob('*/completed.json'))]
    indexed = {(row['question_id'], row['method']): row for row in rows}
    cases = []
    for question in questions:
        candidate = indexed.get((question['id'], primary['candidate']))
        baseline = indexed.get((question['id'], primary['comparator']))
        if candidate and baseline:
            cases.append({'question_id': question['id'], 'type': question['type'], 'question': question['question'],
                          'reference_answer': references[question['id']]['answer'],
                          'candidate_answer': candidate['parsed']['answer'] if candidate['parsed'] else candidate['raw_answer'],
                          'baseline_answer': baseline['parsed']['answer'] if baseline['parsed'] else baseline['raw_answer'],
                          'candidate_em': candidate['answer_em'], 'baseline_em': baseline['answer_em'],
                          'candidate_f1': candidate['answer_f1'], 'baseline_f1': baseline['answer_f1'],
                          'both_answers_token_f1_one': candidate['answer_f1'] == 1 and baseline['answer_f1'] == 1,
                          'difference': candidate['answer_em'] - baseline['answer_em'],
                          'candidate_source_paragraphs': candidate['evidence']['selected_paragraphs'],
                          'baseline_source_paragraphs': baseline['evidence']['selected_paragraphs'],
                          'baseline_has_visible_sources': bool(baseline['evidence']['visible_source_ids'])})
    report = {'id': plan['id'], 'plan_hash': plan['plan_hash'], 'checked_at': datetime.now(timezone.utc).isoformat(),
        'complete': complete, 'saved_answers': len(rows), 'successful_model_answers': sum(not row.get('execution_error') for row in rows),
        'failed_method_tasks': sum(bool(row.get('execution_error')) for row in rows),
        'planned_answers': plan['planned_answers'], 'tables': tables,
        'primary': comparison, 'primary_supported': bool(complete and comparison['cluster_ci95'] and comparison['cluster_ci95'][0] > 0),
        'comparisons': [paired(rows, questions, references, primary['candidate'], method, subset=subset, metric=metric)
                        for subset, method, metric in [('all', 'lightrag_full', 'answer_f1'), ('comparison', 'lightrag_full', 'answer_em'),
                                                      ('all', 'bge', 'answer_f1'), ('all', 'hyde', 'answer_f1')]],
        'usage': model_usage, 'stage_request_counts': dict(stage_counts),
        'graph_states': graph_states, 'completed_graphs': len(graph_states),
        'all_primary_cases': cases,
        'primary_em_wins_with_both_token_f1_one': sum(case['type'] == primary['subset'] and case['difference'] > 0
                                                     and case['both_answers_token_f1_one'] for case in cases),
        'metric_diagnostic_note': 'EM wins with token F1=1 for both answers may reflect ordering/formatting; retained official scores are not automatically a semantic gain.',
        'graph_count_scope': 'Separate question graphs; node/edge counts are not a merged course knowledge graph.',
        'metrics_scope': 'Frozen primary uses schema/citation-constrained parsed answers. Citation-independent EM/F1, paragraph/provenance and supporting-title citation recall are secondary diagnostics; source identity is not semantic entailment or official sentence-level support F1.',
        'common_prompt': True, 'shared_response_and_embedding_cache': True,
        'cost_latency_scope': 'Shared construction/retrieval and identical-prompt reuse; not independent per-method latency/cost trials.',
        'full_context_scope': 'All candidate paragraphs subject to token cap; diagnostic context-volume control, not an equal-two-paragraph comparison.',
        'course_gold': False, 'original_paper_reproduction_complete': False, 'novel_algorithm_claimed': False,
        'all_negative_cases_retained': True, 'analyzer_sha256': sha256(Path(__file__))}
    write_json(folder / 'analysis.json', report)
    write_json(root / 'research/hotpot_model_pilot/analysis.json', report)
    with (folder / 'per_answer.csv').open('w', encoding='utf-8-sig', newline='') as stream:
        columns = ['question_id', 'type', 'method', 'answer_em', 'answer_f1', 'citation_independent_em', 'parse_error']
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: row.get(key) for key in columns} for row in rows)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
        parser.error('Exact pilot ID required')
    value = analyze(ROOT, ROOT / 'data/hotpot_model_pilots' / args.id)
    print(json.dumps({key: value[key] for key in ('id', 'complete', 'saved_answers', 'tables', 'primary', 'primary_supported', 'usage')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
