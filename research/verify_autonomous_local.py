"""Verify public labels, exposure order, exact local inputs and original evidence."""

import argparse
import json
from pathlib import Path

from backend.config import ROOT
from research.autonomous_dataset import read, validate, verify_dataset
from research.evidence_selection_study import normalized
from research.hotpot_model_pilot import now, write_json
from research.local_evidence import pack
from research.local_qa_study import SYSTEM, parse, score_answer
from research.hotpot_qa_core import official_metrics
from research.paper_protocol import content_hash
from research.public_benchmark import sha256


def verify(root, folder):
    protocol = validate(root, folder)
    manifest = verify_dataset(root, folder)
    for name, expected in protocol['spec']['code_sha256'].items():
        if sha256(folder / 'source_original' / name) != expected:
            raise ValueError('Original pre-exposure code not preserved: ' + name)
    if protocol['frozen_at'] >= read(folder / 'validation_access.json')['first_access_attempt']:
        raise ValueError('Protocol not frozen before new question access')
    source_rows, source_count = {}, 0
    for phase in ('validation', 'test'):
        for path in (folder / 'inputs' / phase).glob('*.json'):
            if path.name.endswith('.metadata.json'):
                continue
            meta = read(path.with_suffix('.metadata.json'))
            if sha256(path) != meta['sha256'] or meta['revision'] != protocol['spec']['config']['dataset']['revision']:
                raise ValueError('Public source identity changed')
            source_count += 1
            source_rows.update({entry['row']['id']: entry['row'] for entry in read(path)['rows']})
    evaluator_meta = read(root / 'research/hotpot_model_pilot/evaluator-source.json')
    evaluator = official_metrics(root / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py', evaluator_meta['sha256'])
    answer_count = 0
    for phase in ('validation', 'test'):
        refs = read(folder / phase / 'references.json')
        questions = read(folder / phase / 'questions.json')
        if len({question['question'].casefold().strip() for question in questions}) != len(questions):
            raise ValueError('Duplicate question wording within cohort')
        for question in questions:
            raw = source_rows[question['id']]
            original = normalized(raw)
            for key in ('question', 'type', 'documents'):
                if question[key] != original[key]:
                    raise ValueError('Public question/source text was altered')
            reference = refs[question['id']]
            if reference['reference_answer'] != raw['answer'] or reference['supporting_facts'] != original['supporting_facts']:
                raise ValueError('Reference differs from public human annotation')
            for method in protocol['spec']['config']['methods']:
                path = folder / phase / 'answers' / (question['id'] + '-' + method + '.json')
                if not path.exists():
                    continue
                result = read(path)
                evidence, meta = pack(question['question'], question['documents'], method,
                                      protocol['spec']['config']['local_generation']['token_cap'],
                                      reference['supporting_facts'] if method == 'oracle_support' else None)
                if result['evidence'] != evidence or result['packing'] != meta:
                    raise ValueError('Actual answer evidence differs from frozen packer')
                messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': json.dumps({'question': question['question'], 'evidence': evidence}, ensure_ascii=False)}]
                if result['input_sha256'] != content_hash(messages):
                    raise ValueError('Answer prompt identity differs')
                if 'raw_receipt' in result:
                    receipt = read(folder / 'requests' / result['raw_receipt'])
                    if receipt['request_json']['messages'] != messages or receipt['request_json']['chat_template_kwargs'] != {'enable_thinking': False}:
                        raise ValueError('Local model received unbound inputs')
                    if receipt['response_json']['choices'][0]['message']['content'] != result['raw_answer']:
                        raise ValueError('Saved answer differs from raw local response')
                    if result['parsed'] and parse(result['raw_answer'], evidence) != result['parsed']:
                        raise ValueError('Saved parsed answer differs')
                score = score_answer(result['parsed'], evidence, reference, evaluator)
                if any(result[key] != value for key, value in score.items()):
                    raise ValueError('Saved official-style metrics differ')
                answer_count += 1
    receipts = [read(path) for path in (folder / 'requests').glob('*.json')]
    if any(row['endpoint'] != 'http://127.0.0.1:8777/v1/chat/completions' or row['paid_api'] for row in receipts):
        raise ValueError('Unexpected inference destination')
    reviews = [read(path) for path in (folder / 'course_review').glob('*.json')]
    for row in reviews:
        if row['reviewer_kind'] != 'autonomous' or row['reference_quality'] != 'silver' or row['independent_reviewers']:
            raise ValueError('Course autonomous review mislabeled')
    course = read(folder / 'course_review_summary.json') if (folder / 'course_review_summary.json').exists() else {}
    if course:
        version = course['dataset_version']
        if content_hash(read(folder / 'course_datasets' / (version + '.json'))) != version:
            raise ValueError('Autonomous course freeze hash differs')
    for path in (folder / 'course_review_normalized').glob('*.json'):
        from research.normalize_autonomous_reviews import normalize
        original_path = folder / 'course_review' / path.name
        row = read(path)
        expected = {**normalize(read(original_path)), 'original_review_sha256': sha256(original_path)}
        if row != expected:
            raise ValueError('Autonomous format normalization changed a critique or answer')
    runtime = read(root / 'data/local_runtime/runtime_spec.json')
    if sha256(root / 'data/local_runtime' / runtime['model']['filename']) != runtime['model']['sha256']:
        raise ValueError('Local inference weights changed')
    for name, expected in runtime['installed_files'].items():
        if sha256(root / 'data/local_runtime' / name) != expected:
            raise ValueError('Installed llama.cpp binary changed')
    report = {'id': protocol['id'], 'checked_at': now(), 'public_questions_verified': sum(row['questions'] for row in manifest['cohorts'].values()),
              'raw_public_source_pages_verified': source_count, 'publisher_answers_unchanged': True,
              'source_sentences_unchanged': True, 'local_qa_outcomes_verified': answer_count,
              'local_request_records_verified': len(receipts), 'paid_api_requests': 0,
              'course_autonomous_reviews': len(reviews), 'course_auto_approved': course.get('autonomous_approved'),
              'same_model_review_prompts_not_independent': True, 'official_hidden_test_used': False,
              'protocol_before_first_new_data_access': True, 'dataset_revision_verified': True,
              'weights_sha256_verified': runtime['model']['sha256'], 'runtime_tag': runtime['tag'],
              'code_amendment': read(folder / 'code_amendment.json') if (folder / 'code_amendment.json').exists() else None,
              'scope': 'public distractor evidence/QA component plus course autonomous silver; not original LightRAG paper reproduction'}
    write_json(folder / 'verification.json', report)
    write_json(Path(root) / 'research/local_study/verification.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', required=True)
    args = parser.parse_args()
    if len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
        parser.error('Exact local study ID required')
    print(json.dumps(verify(ROOT, ROOT / 'data/local_research' / args.id), ensure_ascii=False))


if __name__ == '__main__':
    main()
