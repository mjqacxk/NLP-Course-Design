"""Frozen empty-evidence and explicit date-swap probes, separate from QA accuracy."""

import argparse
import copy
import json

from backend.config import ROOT
from research.chronology_study import STRONG_SYSTEM, read
from research.grounded_comparison import compare
from research.hotpot_model_pilot import now, write_json
from research.large_local_client import LocalStudyClient
from research.large_local_study import validate, verify_dataset
from research.local_qa_study import parse
from research.paper_protocol import content_hash
from research.hotpot_qa_core import official_metrics


def probes(folder, config):
    ids = set(read(folder / 'diagnostic_ids.json'))
    questions = read(folder / 'questions.json')
    result = [{'id': 'empty-' + q['id'], 'question_id': q['id'], 'question': q['question'], 'evidence': [],
               'condition': 'empty_evidence', 'expected': 'insufficient evidence', 'synthetic': True} for q in questions if q['id'] in ids]
    chosen = sorted(questions, key=lambda q: content_hash(['date-swap-control', q['id']]))
    for q in chosen:
        path = folder / 'primary/results' / (q['id'] + '-strong_reader.json')
        evidence = read(path)['evidence']
        proof = compare(q['question'], evidence)
        if not proof['applied']:
            continue
        swapped = copy.deepcopy(evidence)
        a, b = proof['proof']['operands']
        for original, replacement in ((a, b), (b, a)):
            sentence = next(row for row in swapped if row['id'] == original['source_id'])
            start, stop = original['span']
            if sentence['text'][start:stop] != original['quote']:
                raise ValueError('Counterfactual source span differs')
            sentence['text'] = sentence['text'][:start] + replacement['quote'] + sentence['text'][stop:]
        opposite = compare(q['question'], swapped)
        if not opposite['applied'] or opposite['answer'] == proof['answer']:
            continue
        result.append({'id': 'dateswap-' + q['id'], 'question_id': q['id'], 'question': q['question'],
                       'evidence': swapped, 'condition': 'synthetic_date_swap', 'expected': opposite['answer'],
                       'synthetic': True, 'original_proof': proof, 'counterfactual_proof': opposite,
                       'original_evidence_sha256': content_hash(evidence)})
        if sum(row['condition'] == 'synthetic_date_swap' for row in result) == config['diagnostics']['max_date_counterfactuals']:
            break
    return result


def run(root, folder):
    protocol = validate(root, folder)
    verify_dataset(folder)
    config = protocol['spec']['config']
    if not read(folder / 'summary.json')['cohorts']['primary']['complete']:
        raise ValueError('Complete all primary outcomes before diagnostic probes')
    candidates = probes(folder, config)
    target = folder / 'diagnostics/probe_manifest.json'
    if target.exists() and read(target) != candidates:
        raise ValueError('Diagnostic probe selection changed')
    write_json(target, candidates)
    meta = read(root / 'research/hotpot_model_pilot/evaluator-source.json')
    metric = official_metrics(root / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py', meta['sha256'])
    for probe in candidates:
        path = folder / 'diagnostics/results' / (probe['id'] + '.json')
        if path.exists():
            continue
        client = LocalStudyClient(folder / 'inference/diagnostics' / probe['id'], 'qwen3-4b-q4km', 8777)
        messages = [{'role': 'system', 'content': STRONG_SYSTEM}, {'role': 'user', 'content': json.dumps({'question': probe['question'], 'evidence': probe['evidence']}, ensure_ascii=False)}]
        raw, receipt = client.invoke(messages)
        parsed, error = None, None
        try:
            parsed = parse(raw, probe['evidence'])
        except (ValueError, TypeError) as exc:
            error = str(exc)
        answer = parsed['answer'] if parsed else ''
        write_json(path, {**probe, 'parsed': parsed, 'parse_error': error, 'raw_answer': raw,
                          'receipt': str(receipt.relative_to(folder)), 'input_sha256': content_hash(messages),
                          'expected_answer_em': float(metric['exact_match_score'](answer, probe['expected'])),
                          'excluded_from_ordinary_accuracy': True, 'completed_at': now()})
    rows = [read(path) for path in (folder / 'diagnostics/results').glob('*.json')]
    summary = {'id': protocol['id'], 'checked_at': now(), 'complete': len(rows) == len(candidates),
               'conditions': {kind: {'n': sum(row['condition'] == kind for row in rows),
                                      'expected_response_matches': sum(row['condition'] == kind and row['expected_answer_em'] == 1 for row in rows)}
                              for kind in ('empty_evidence', 'synthetic_date_swap')},
               'synthetic_only': True, 'ordinary_accuracy_denominator_modified': False, 'paid_api_requests': 0,
               'limitations': 'Local program-generated probes test input dependence, not factual truth of altered text or human faithfulness ratings.'}
    write_json(folder / 'diagnostics/summary.json', summary)
    write_json(root / 'research/large_study/diagnostics.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
        parser.error('Exact large study ID required')
    from research.stage5_experiments import run_lock
    folder = ROOT / 'data/large_local_studies' / args.id
    with run_lock(folder):
        print(json.dumps(run(ROOT, folder), ensure_ascii=False))


if __name__ == '__main__':
    main()
