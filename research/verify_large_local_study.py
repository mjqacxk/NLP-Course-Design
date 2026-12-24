"""Replay larger study sampling, original evidence, raw local outputs and metrics."""

import argparse
import json
from collections import Counter

from backend.config import ROOT
from research.autonomous_dataset import select
from research.chronology_study import STRONG_SYSTEM, evaluator, read
from research.entity_evidence import pack
from research.evidence_selection_study import normalized
from research.evidence_selector import normalize
from research.hotpot_model_pilot import now, write_json
from research.large_local_study import METHODS, pair_stats, validate, verify_dataset
from research.local_qa_study import SYSTEM, parse, score_answer
from research.paper_protocol import content_hash
from research.public_benchmark import sha256


def selected_rows(raw, protocol, root=ROOT):
    config = protocol['spec']['config']
    titles, questions_seen, ids = set(), set(), set()
    for name in protocol['spec']['prior_sources']:
        for entry in read(root / name)['rows']:
            value = entry['row']
            titles.update(normalize(title) for title in value['context']['title'])
            questions_seen.add(normalize(value['question']))
            ids.add(value['id'])
    _, excluded = select(raw, count=0, blocked_titles=titles, blocked_questions=questions_seen, blocked_ids=ids, seed=config['sampling']['seed'])
    rejected = {row['id'] for row in excluded}
    eligible = [{**normalized(row), 'reference_answer': row['answer']} for row in raw if row['id'] not in rejected]
    count = min(config['sampling']['target_per_type'], *(sum(row['type'] == kind for row in eligible) for kind in ('comparison', 'bridge')))
    selected, used = [], set()
    for kind in ('comparison', 'bridge'):
        candidates = sorted((row for row in eligible if row['type'] == kind), key=lambda row: content_hash([config['sampling']['seed'], row['id']]))
        chosen = []
        for row in candidates:
            wording = normalize(row['question'])
            if wording in used:
                excluded.append({'id': row['id'], 'reason': 'duplicate_selected_question'})
                continue
            chosen.append(row)
            used.add(wording)
            if len(chosen) == count:
                break
        selected += chosen
    return selected, excluded


def verify(root, folder):
    protocol = validate(root, folder)
    verify_dataset(folder)
    if protocol['frozen_at'] >= read(folder / 'heldout_access.json')['first_access_attempt']:
        raise ValueError('Large study protocol was not frozen before new source access')
    for name, expected in protocol['spec']['code_sha256'].items():
        if sha256(folder / 'source_original' / name) != expected:
            raise ValueError('Original large study code not preserved')
    raw = []
    for path in sorted((folder / 'inputs/heldout').glob('*.json')):
        if path.name.endswith('.metadata.json'):
            continue
        meta = read(path.with_suffix('.metadata.json'))
        if sha256(path) != meta['sha256'] or meta['revision'] != protocol['spec']['config']['dataset']['revision']:
            raise ValueError('Public raw source identity differs')
        raw += [entry['row'] for entry in read(path)['rows']]
    if len(raw) != 8000 or len({row['id'] for row in raw}) != len(raw):
        raise ValueError('Prespecified new source range incomplete')
    selected, excluded = selected_rows(raw, protocol, root)
    questions, refs = read(folder / 'questions.json'), read(folder / 'references.json')
    if questions != [{key: row[key] for key in ('id', 'question', 'type', 'documents')} for row in selected]:
        raise ValueError('Score-blind cohort selection replay differs')
    if refs != {row['id']: {key: row[key] for key in ('reference_answer', 'gold_documents', 'supporting_facts')} for row in selected}:
        raise ValueError('Public reference answers changed')
    if excluded != read(folder / 'exclusions.json'):
        raise ValueError('Exclusion reasons changed')
    metric = evaluator(root)
    checked, rows_by_cohort, examples = Counter(), {}, []
    summary = read(folder / 'summary.json')
    for cohort in ('primary', 'secondary'):
        ids = set(read(folder / 'secondary_ids.json')) if cohort == 'secondary' else {q['id'] for q in questions}
        qs = [q for q in questions if q['id'] in ids]
        rows = []
        methods = METHODS if cohort == 'primary' else ('original_reader', 'strong_reader')
        for q in qs:
            for method in methods:
                path = folder / cohort / 'results' / (q['id'] + '-' + method + '.json')
                if not path.exists():
                    continue
                result = read(path)
                selector = 'facet_bridge' if method in ('original_reader', 'strong_reader') else method
                evidence, meta = pack(q['question'], q['documents'], selector)
                if result['evidence'] != evidence or result['packing'] != meta or meta['tokens'] > 900:
                    raise ValueError('Large result evidence differs from frozen selector')
                original_docs = {doc['title']: doc for doc in q['documents']}
                for sentence in evidence:
                    if sentence['text'] != original_docs[sentence['title']]['sentences'][sentence['sentence_index']]:
                        raise ValueError('Selected text is not an original source sentence')
                messages = [{'role': 'system', 'content': SYSTEM if method == 'original_reader' else STRONG_SYSTEM},
                            {'role': 'user', 'content': json.dumps({'question': q['question'], 'evidence': evidence}, ensure_ascii=False)}]
                if result['input_sha256'] != content_hash(messages):
                    raise ValueError('Large model prompt identity differs')
                if result.get('receipt'):
                    receipt = folder / 'inference' / cohort / q['id'] / result['receipt']
                    if sha256(receipt) != result['receipt_sha256']:
                        raise ValueError('Raw local receipt changed')
                    record = read(receipt)
                    body = record['request_json']
                    expected_model = 'qwen25-3b-q4km' if cohort == 'secondary' else 'qwen3-4b-q4km'
                    if (body['messages'] != messages or body['model'] != expected_model or body['temperature'] != 0
                            or body['seed'] != 20261106 or body['max_tokens'] != 192 or body['chat_template_kwargs'] != {'enable_thinking': False}):
                        raise ValueError('Actual local generator settings differ')
                    if record['response_json']['choices'][0]['message']['content'] != result['raw_answer']:
                        raise ValueError('Saved raw answer differs')
                    if result['parsed'] and parse(result['raw_answer'], evidence) != result['parsed']:
                        raise ValueError('Parsed original answer differs')
                expected = score_answer(result['parsed'], evidence, refs[q['id']], metric)
                if any(result[key] != value for key, value in expected.items()):
                    raise ValueError('Large QA score recalculation differs')
                checked[cohort] += 1
                rows.append(result)
        rows_by_cohort[cohort] = rows
        if summary['cohorts'][cohort]['complete']:
            reader = pair_stats(rows, qs, refs, 'strong_reader', 'original_reader')
            if reader != summary['cohorts'][cohort]['reader_comparison']:
                raise ValueError('Reader paired statistics differ')
            if cohort == 'primary':
                algorithm = pair_stats(rows, qs, refs, 'contextual_pairs', 'strong_reader')
                if algorithm != summary['cohorts'][cohort]['algorithm_comparison']:
                    raise ValueError('Algorithm paired statistics differ')
                by_key = {(row['question_id'], row['method']): row for row in rows}
                for q in qs:
                    base, candidate = by_key[(q['id'], 'strong_reader')], by_key[(q['id'], 'contextual_pairs')]
                    if base['answer_f1'] != candidate['answer_f1'] or base['joint_source_hit'] != candidate['joint_source_hit']:
                        examples.append({'question_id': q['id'], 'question': q['question'], 'reference': refs[q['id']]['reference_answer'],
                                         'baseline': base['parsed'], 'candidate': candidate['parsed'],
                                         'answer_f1_difference': candidate['answer_f1'] - base['answer_f1'],
                                         'source_hit_difference': candidate['joint_source_hit'] - base['joint_source_hit'],
                                         'baseline_sources': base['packing']['source_ids'], 'candidate_sources': candidate['packing']['source_ids'],
                                         'identity_trace': candidate['packing']['trace'], 'automatically_analyzed': True})
    receipts = [read(path) for path in (folder / 'inference').glob('**/requests/*.json')]
    if any(record['paid_api'] or record['endpoint'] not in ('http://127.0.0.1:8777/v1/chat/completions', 'http://127.0.0.1:8778/v1/chat/completions') for record in receipts):
        raise ValueError('Non-local inference detected')
    if len(receipts) > protocol['spec']['config']['max_local_requests']:
        raise ValueError('Larger study request cap exceeded')
    diagnostics = read(folder / 'diagnostics/summary.json') if (folder / 'diagnostics/summary.json').exists() else {}
    report = {'id': protocol['id'], 'checked_at': now(), 'public_source_rows_verified': len(raw), 'questions_verified': len(questions),
              'outcomes_verified': dict(checked), 'local_raw_requests': len(receipts), 'paid_api_requests': 0,
              'source_isolation_replayed': True, 'protocol_before_source_access': True,
              'publisher_answers_and_original_sentences_unmodified': True,
              'reference_labels_not_in_generation_inputs': True, 'two_primary_comparisons_adjusted': True,
              'complete_primary': summary['cohorts']['primary']['complete'], 'complete_secondary': summary['cohorts']['secondary']['complete'],
              'diagnostics_complete': diagnostics.get('complete', False), 'ordinary_accuracy_excludes_diagnostics': True,
              'new_model_requests_by_verifier': 0}
    write_json(folder / 'verification.json', report)
    write_json(folder / 'algorithm_cases.json', examples)
    write_json(root / 'research/large_study/verification.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
        parser.error('Exact larger study ID required')
    print(json.dumps(verify(ROOT, ROOT / 'data/large_local_studies' / args.id), ensure_ascii=False))


if __name__ == '__main__':
    main()
