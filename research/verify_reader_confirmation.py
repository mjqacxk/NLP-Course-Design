"""Independently replay held-out sampling, exact prompts and public answer scoring."""

import argparse
import json
from collections import Counter

from backend.config import ROOT
from research.autonomous_dataset import select
from research.chronology_study import STRONG_SYSTEM, evaluator, read
from research.evidence_selection_study import normalized
from research.evidence_selector import normalize
from research.hotpot_model_pilot import now, write_json
from research.local_evidence import pack
from research.local_qa_study import SYSTEM, parse, score_answer
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reader_confirmation import validate


def case_kind(original, candidate, reference, metric):
    if candidate['answer_f1'] == original['answer_f1']:
        return 'answer_f1_tie'
    if candidate['answer_f1'] < original['answer_f1']:
        return 'regression'
    old = metric['normalize_answer'](original['parsed']['answer'] if original['parsed'] else '')
    new = metric['normalize_answer'](candidate['parsed']['answer'] if candidate['parsed'] else '')
    gold = metric['normalize_answer'](reference['reference_answer'])
    if gold and ' ' + gold + ' ' in ' ' + old + ' ' and new == gold:
        return 'format_or_short_answer_normalization'
    if old == 'insufficient evidence':
        return 'abstention_recovery_requires_evidence_audit'
    if old in ('yes', 'no') and gold not in ('yes', 'no'):
        return 'answer_type_correction'
    return 'content_change_requires_evidence_audit'


def verify(root, folder):
    protocol = validate(root, folder)
    config = protocol['spec']['config']
    manifest = read(folder / 'dataset.json')
    if sha256(folder / 'discovery/chronology_status.json') != protocol['spec']['discovery_status_sha256']:
        raise ValueError('The discovery result used to select the candidate was not preserved')
    access = read(folder / 'confirmation_access.json')
    if protocol['frozen_at'] >= access['first_access_attempt']:
        raise ValueError('Confirmation protocol was not frozen before source access')
    for name, expected in manifest['files'].items():
        if sha256(folder / name) != expected:
            raise ValueError('Frozen confirmation dataset changed')
    for name, expected in protocol['spec']['code_sha256'].items():
        if sha256(folder / 'source_original' / name) != expected:
            raise ValueError('Original protocol code not archived')
    titles, old_questions, ids = set(), set(), set()
    for name in protocol['spec']['previous_sources']:
        for entry in read(root / name)['rows']:
            row = entry['row']
            titles.update(normalize(title) for title in row['context']['title'])
            old_questions.add(normalize(row['question']))
            ids.add(row['id'])
    raw = []
    for path in sorted((folder / 'inputs/confirmation').glob('*.json')):
        if path.name.endswith('.metadata.json'):
            continue
        meta = read(path.with_suffix('.metadata.json'))
        if sha256(path) != meta['sha256'] or meta['revision'] != config['dataset']['revision']:
            raise ValueError('Public confirmation source changed')
        raw += [entry['row'] for entry in read(path)['rows']]
    _, excluded = select(raw, count=0, blocked_titles=titles, blocked_questions=old_questions, blocked_ids=ids, seed=config['sampling']['seed'])
    if excluded != read(folder / 'exclusions.json'):
        raise ValueError('Exclusion decisions changed')
    rejected = {row['id'] for row in excluded}
    eligible = [{**normalized(row), 'reference_answer': row['answer']} for row in raw if row['id'] not in rejected]
    count = min(config['sampling']['per_type'], *(sum(row['type'] == kind for row in eligible) for kind in ('comparison', 'bridge')))
    selected = []
    for kind in ('comparison', 'bridge'):
        selected += sorted((row for row in eligible if row['type'] == kind), key=lambda row: content_hash([config['sampling']['seed'], row['id']]))[:count]
    questions, references = read(folder / 'questions.json'), read(folder / 'references.json')
    if questions != [{key: row[key] for key in ('id', 'question', 'type', 'documents')} for row in selected]:
        raise ValueError('Prospective cohort selection replay differs')
    if references != {row['id']: {key: row[key] for key in ('reference_answer', 'gold_documents', 'supporting_facts')} for row in selected}:
        raise ValueError('Publisher reference answers changed')
    if len({normalize(q['question']) for q in questions}) != len(questions):
        raise ValueError('Duplicate confirmation question wording')
    metric = evaluator(root)
    cases, checked = [], 0
    for question in questions:
        qid = question['id']
        evidence, _ = pack(question['question'], question['documents'], 'facet_bridge', 900)
        pair = {}
        for method in ('original_reader', 'instructed_reader'):
            path = folder / 'results' / (qid + '-' + method + '.json')
            if not path.exists():
                continue
            result = read(path)
            messages = [{'role': 'system', 'content': SYSTEM if method == 'original_reader' else STRONG_SYSTEM},
                        {'role': 'user', 'content': json.dumps({'question': question['question'], 'evidence': evidence}, ensure_ascii=False)}]
            if result['input_sha256'] != content_hash(messages) or result['evidence'] != evidence:
                raise ValueError('Reader evidence or system prompt changed')
            if 'raw_receipt' in result:
                receipt = read(folder / 'requests' / result['raw_receipt'])
                body = receipt['request_json']
                if (body['messages'] != messages or body['model'] != 'qwen3-4b-q4km' or body['temperature'] != 0
                        or body['seed'] != 20261106 or body['max_tokens'] != 192 or body['chat_template_kwargs'] != {'enable_thinking': False}):
                    raise ValueError('Actual local reader request differs')
                if receipt['response_json']['choices'][0]['message']['content'] != result['raw_answer']:
                    raise ValueError('Saved response differs from original local response')
                if result['parsed'] and parse(result['raw_answer'], evidence) != result['parsed']:
                    raise ValueError('Saved answer parsing differs')
            scores = score_answer(result['parsed'], evidence, references[qid], metric)
            if any(result[key] != value for key, value in scores.items()):
                raise ValueError('Saved confirmation score differs')
            pair[method] = result
            checked += 1
        if len(pair) == 2:
            original, candidate = pair['original_reader'], pair['instructed_reader']
            if original['answer_f1'] != candidate['answer_f1']:
                predicted = {(s['title'], s['sentence_index']) for s in evidence if candidate['parsed'] and s['id'] in candidate['parsed']['citations']}
                gold = {tuple(s) for s in references[qid]['supporting_facts']}
                cases.append({'question_id': qid, 'question': question['question'], 'type': question['type'],
                              'reference_answer': references[qid]['reference_answer'], 'original': original['parsed'], 'candidate': candidate['parsed'],
                              'f1_difference': candidate['answer_f1'] - original['answer_f1'],
                              'case_kind': case_kind(original, candidate, references[qid], metric),
                              'candidate_cites_all_gold_support': gold <= predicted, 'gold_support': references[qid]['supporting_facts'],
                              'evidence': evidence, 'human_entailment_verified': False})
    receipts = [read(path) for path in (folder / 'requests').glob('*.json')]
    if len(receipts) > config['generation']['max_local_requests'] or any(row['endpoint'] != config['generation']['endpoint'] or row['paid_api'] for row in receipts):
        raise ValueError('Confirmation inference scope exceeded')
    report = {'id': protocol['id'], 'checked_at': now(), 'source_rows': len(raw), 'questions': len(questions),
              'types': dict(Counter(q['type'] for q in questions)), 'method_outcomes_verified': checked,
              'local_raw_requests_verified': len(receipts), 'paid_api_requests': 0,
              'same_retrieved_evidence_and_generator_settings': True, 'single_prespecified_primary': True,
              'protocol_before_new_source_access': True, 'publisher_answers_unmodified': True,
              'changed_case_kinds': dict(Counter(row['case_kind'] for row in cases)),
              'case_categorization': 'automatic diagnosis, not human adjudication', 'official_hidden_test_used': False}
    write_json(folder / 'cases.json', cases)
    write_json(folder / 'verification.json', report)
    write_json(root / 'research/reader_confirmation/verification.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
        parser.error('Exact reader confirmation ID required')
    print(json.dumps(verify(ROOT, ROOT / 'data/reader_confirmations' / args.id), ensure_ascii=False))


if __name__ == '__main__':
    main()
