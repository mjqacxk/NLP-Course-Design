"""Independently replay the fixed cohort, model inputs, date witnesses and scores."""

import argparse
import json
from collections import Counter

from backend.config import ROOT
from research.chronology_study import CODE, STRONG_SYSTEM, evaluator, prior_files, read, validate
from research.autonomous_dataset import prior_identities, select
from research.evidence_selection_study import normalized
from research.grounded_comparison import compare
from research.hotpot_model_pilot import now, write_json
from research.local_evidence import pack
from research.local_qa_study import SYSTEM, parse, score_answer
from research.paper_protocol import content_hash
from research.public_benchmark import sha256


def verify(root, folder):
    protocol = validate(root, folder)
    config = protocol['spec']['config']
    manifest = read(folder / 'dataset_manifest.json')
    if protocol['frozen_at'] >= read(folder / 'source_access.json')['first_access_attempt']:
        raise ValueError('New data was accessed before freezing')
    for name, expected in manifest['files'].items():
        if sha256(folder / name) != expected:
            raise ValueError('Frozen dataset changed')
    raw = []
    for path in sorted((folder / 'inputs').glob('*.json')):
        if path.name.endswith('.metadata.json'):
            continue
        meta = read(path.with_suffix('.metadata.json'))
        if sha256(path) != meta['sha256'] or meta['revision'] != config['dataset']['revision']:
            raise ValueError('Public source revision/hash changed')
        raw += [entry['row'] for entry in read(path)['rows']]
    if len(raw) != 905 or len({row['id'] for row in raw}) != len(raw):
        raise ValueError('Raw independent source range differs')
    titles, questions_seen, ids = prior_identities(root)
    # No other chronology experiment existed when this protocol was frozen.
    for path in prior_files(root, protocol['id']):
        if 'chronology_studies' in path.parts:
            if path.relative_to(root).as_posix() not in protocol['spec']['prior_source_sha256']:
                raise ValueError('Later chronology exposures require historical replay rather than live prior scan')
    _, excluded = select(raw, count=0, blocked_titles=titles, blocked_questions=questions_seen, blocked_ids=ids, seed=config['sampling']['seed'])
    if excluded != read(folder / 'exclusions.json'):
        raise ValueError('Source exclusion replay differs')
    rejected = {row['id'] for row in excluded}
    eligible = [{**normalized(row), 'reference_answer': row['answer']} for row in raw if row['id'] not in rejected]
    def order(row):
        return content_hash([config['sampling']['seed'], row['id']])
    comparisons = sorted((row for row in eligible if row['type'] == 'comparison'), key=order)[:config['sampling']['max_comparison']]
    bridges = sorted((row for row in eligible if row['type'] == 'bridge'), key=order)[:len(comparisons)]
    selected = comparisons + bridges
    questions, references = read(folder / 'questions.json'), read(folder / 'references.json')
    if questions != [{key: row[key] for key in ('id', 'question', 'type', 'documents')} for row in selected]:
        raise ValueError('Cohort selection changed')
    if references != {row['id']: {key: row[key] for key in ('reference_answer', 'supporting_facts', 'gold_documents')} for row in selected}:
        raise ValueError('Publisher reference answers changed')
    if len({row['question'].casefold().strip() for row in questions}) != len(questions):
        raise ValueError('Duplicate independent questions')
    metric = evaluator(root)
    checked, proofs, unchanged_bridges, cases = 0, 0, 0, []
    for question in questions:
        qid = question['id']
        evidence, _ = pack(question['question'], question['documents'], 'facet_bridge', 900)
        for method in ('original_reader', 'instructed_reader', 'untyped_dates', 'grounded_dates'):
            path = folder / 'results' / (qid + '-' + method + '.json')
            if not path.exists():
                continue
            result = read(path)
            if result['evidence'] != evidence:
                raise ValueError('Methods received different original evidence')
            base_method = 'original_reader' if method == 'original_reader' else 'instructed_reader'
            base = read(folder / 'results' / (qid + '-' + base_method + '.json'))
            messages = [{'role': 'system', 'content': SYSTEM if base_method == 'original_reader' else STRONG_SYSTEM},
                        {'role': 'user', 'content': json.dumps({'question': question['question'], 'evidence': evidence}, ensure_ascii=False)}]
            if base['input_sha256'] != content_hash(messages):
                raise ValueError('Reader prompt not bound')
            if 'raw_receipt' in base:
                receipt = read(folder / 'requests' / base['raw_receipt'])
                if receipt['request_json']['messages'] != messages or receipt['endpoint'] != 'http://127.0.0.1:8777/v1/chat/completions':
                    raise ValueError('Raw local request differs')
                if receipt['response_json']['choices'][0]['message']['content'] != base['raw_answer']:
                    raise ValueError('Raw local answer differs')
                if base['parsed'] and parse(base['raw_answer'], evidence) != base['parsed']:
                    raise ValueError('Saved reader JSON differs')
            if method in ('untyped_dates', 'grounded_dates'):
                proof = compare(question['question'], evidence, variant='typed' if method == 'grounded_dates' else 'untyped')
                expected = {'answer': proof['answer'], 'citations': proof['citations']} if proof['applied'] else base['parsed']
                if result['comparison'] != proof or result['parsed'] != expected or result['raw_answer'] != base['raw_answer']:
                    raise ValueError('Deterministic comparison replay differs')
                if proof['applied']:
                    for operand in proof['proof']['operands']:
                        original = next(row for row in evidence if row['id'] == operand['source_id'])
                        if original['text'][slice(*operand['span'])] != operand['quote']:
                            raise ValueError('Comparison operand not present in original sentence')
                if method == 'grounded_dates':
                    proofs += proof['applied']
                    if question['type'] == 'bridge' and result['parsed'] == base['parsed']:
                        unchanged_bridges += 1
                    if result['answer_f1'] != base['answer_f1'] or proof['applied']:
                        cases.append({'question_id': qid, 'question': question['question'], 'type': question['type'],
                                      'reference': references[qid]['reference_answer'], 'baseline': base['parsed'], 'candidate': result['parsed'],
                                      'difference': result['answer_f1'] - base['answer_f1'], 'proof': proof})
            scores = score_answer(result['parsed'], evidence, references[qid], metric)
            if any(result[key] != value for key, value in scores.items()):
                raise ValueError('Metric re-calculation differs')
            checked += 1
    receipts = [read(path) for path in (folder / 'requests').glob('*.json')]
    if len(receipts) > config['accounting']['max_local_requests'] or any(row['paid_api'] or row['endpoint'] != config['generation']['endpoint'] for row in receipts):
        raise ValueError('Local inference scope differs')
    report = {'id': protocol['id'], 'checked_at': now(), 'public_source_rows': len(raw), 'questions': len(questions),
              'types': dict(Counter(q['type'] for q in questions)), 'method_outcomes_verified': checked,
              'typed_comparisons_verified': proofs, 'bridge_answers_unchanged': unchanged_bridges,
              'local_raw_requests_verified': len(receipts), 'paid_api_requests': 0,
              'same_evidence_for_all_methods': True, 'original_dates_and_scores_verified': True,
              'selection_replayed_without_performance_filter': True, 'protocol_before_new_source_access': True,
              'source_files': len(manifest['sources']), 'code_files': len(CODE), 'scope': config['scope']}
    write_json(folder / 'verification.json', report)
    write_json(folder / 'cases.json', cases)
    write_json(root / 'research/chronology/verification.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
        parser.error('Exact chronology study ID required')
    print(json.dumps(verify(ROOT, ROOT / 'data/chronology_studies' / args.id), ensure_ascii=False))


if __name__ == '__main__':
    main()
