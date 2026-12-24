"""Recompute course Silver and exact-page refusal metrics with separate denominators."""

import argparse
import json
from collections import Counter
from pathlib import Path

from research.confirmation_analysis import ledger_usage, verified_outcome
from research.course_grade import ROLES, SYSTEM, grade_payload, schema_for
from research.course_silver import verify_call
from research.course_sources import read
from research.course_study import prepare
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def citation_scores(parsed, evidence, reference, sources):
    by_index = {row['source_index']: row for row in sources.values()}
    supplied, cited = set(), set()
    for row in evidence:
        source_index, line_index = [int(value) for value in row['id'][1:].split(':')]
        source = by_index[source_index]
        original_line = source['original_ocr_line_numbers'][line_index]
        pair = source['course_source_id'], original_line
        supplied.add(pair)
        if parsed and row['id'] in parsed['citations']:
            cited.add(pair)
    gold = {(row['source_id'], line) for row in reference['evidence'] for line in range(row['start_line'], row['end_line'] + 1)}
    precision, recall = (len(cited & gold) / len(cited) if cited else 0.), (len(cited & gold) / len(gold) if gold else 0.)
    return {'silver_support_precision': precision, 'silver_support_recall': recall,
            'silver_support_f1': 2 * precision * recall / (precision + recall) if precision + recall else 0.,
            'provided_silver_support_recall': len(supplied & gold) / len(gold) if gold else None,
            'complete_reference_page_hit': float(set(reference['source_ids']) <= {key for key, _ in supplied}) if gold else None,
            'citation_identity_valid': parsed is not None, 'cited_original_page_line_pairs': sorted([list(pair) for pair in cited])}


def rubric_scores(parsed, reference, grades):
    expected = set(ROLES)
    complete = set(grades) == expected and all(row is not None for row in grades.values())
    points = {point['id'] for point in reference['required_points']}
    if not complete or parsed is None:
        return {'grading_complete': complete, 'agreed_necessary_point_recall': 0. if points else None,
                'rubric_scope_refusal_correct': 0. if reference['expected_refusal'] else None,
                'agreed_source_faithful': 0., 'critic_point_disagreement': None}
    covered = [set(grades[role]['covered_point_ids']) & points for role in ROLES]
    agreement = set.intersection(*covered)
    faithful = all(row['source_claim_consistent'] and not row['unsupported_claims'] for row in grades.values())
    refused = (reference['expected_refusal'] and not parsed['citations'] and faithful
               and all(row['explicit_refusal'] and row['respects_requested_page'] for row in grades.values()))
    return {'grading_complete': True, 'agreed_necessary_point_recall': len(agreement) / len(points) if points else None,
            'rubric_scope_refusal_correct': float(refused) if reference['expected_refusal'] else None,
            'agreed_source_faithful': float(faithful),
            'critic_point_disagreement': float(covered[0] != covered[1]) if points else None}


def aggregate(records, methods):
    answerable = [r for r in records if not r['expected_refusal']]
    refusal = [r for r in records if r['expected_refusal']]
    result = {}
    for method in methods:
        ordinary = [r['scores'][method] for r in answerable if method in r['scores']]
        negative = [r['scores'][method] for r in refusal if method in r['scores']]

        def mean(rows, key):
            values = [row[key] for row in rows if row.get(key) is not None]
            return sum(values) / len(values) if values else None

        result[method] = {'answerable_planned': len(answerable), 'answerable_outcomes': len(ordinary),
            'scope_refusal_planned': len(refusal), 'scope_refusal_outcomes': len(negative),
            'answer_failures': sum(row['answer_failed'] for row in ordinary + negative),
            'grading_failures_with_parseable_answers': sum(not row['grading_complete'] and not row['answer_failed'] for row in ordinary + negative),
            'silver_point_recall_completed': mean(ordinary, 'agreed_necessary_point_recall'),
            'silver_citation_f1_completed': mean(ordinary, 'silver_support_f1'),
            'agreed_source_faithful_completed': mean(ordinary, 'agreed_source_faithful'),
            'scope_refusal_correct_completed': mean(negative, 'rubric_scope_refusal_correct'),
            'reader_elapsed_s_completed': mean(ordinary + negative, 'reader_elapsed_s'),
            'logical_retrieval_and_reader_s_completed': mean(ordinary + negative, 'logical_retrieval_and_reader_s'),
            'missing_ordinary_results': len(answerable) - len(ordinary), 'missing_refusal_results': len(refusal) - len(negative),
            'ordinary_accuracy_denominator_includes_refusals': False}
    return result


def recompute(root=ROOT):
    root = Path(root)
    folder, spec, _, sources = prepare(root)
    references = read(root / spec['cohort_folder'] / 'references.json')
    questions = read(folder / 'questions.json')
    if set(references) != {q['id'] for q in questions} or sum(r['expected_refusal'] for r in references.values()) != 20:
        raise ValueError('The course reference grid or separate refusal denominator differs')
    expected_answers = {q['id'] + '-' + m + '.json' for q in questions for m in spec['methods']}
    expected_grades = {name[:-5] + '-' + role + '.json' for name in expected_answers for role in ROLES}
    if any(p.name not in expected_answers for p in (folder / 'primary').glob('*.json')) or any(p.name not in expected_grades for p in (folder / 'grades').glob('*.json')):
        raise ValueError('Unplanned course answer or grading records must not be silently excluded')
    records, hashes = [], {}
    for question in questions:
        reference = references[question['id']]
        record = {'id': question['id'], 'type': question['type'], 'expected_refusal': reference['expected_refusal'], 'scores': {}}
        for method in spec['methods']:
            path = folder / 'primary' / (question['id'] + '-' + method + '.json')
            if not path.exists():
                continue
            answer, parsed, evidence = verified_outcome(path, folder, sources)
            hashes[path.relative_to(folder).as_posix()] = sha256(path)
            grades = {}
            for role in ROLES:
                rating = folder / 'grades' / (path.stem + '-' + role + '.json')
                if not rating.exists():
                    continue
                row = read(rating)
                if row['answer_sha256'] != sha256(path):
                    raise ValueError('The course answer changed after its anonymous rubric rating')
                if parsed is None:
                    if not row.get('deterministic_failed_answer') or row.get('model_requests') != 0:
                        raise ValueError('A failed course answer must not acquire an invented model rating')
                    grades[role] = None
                else:
                    verify_call(row, folder / 'grading', SYSTEM + ROLES[role], grade_payload(question, answer, reference, sources), schema_for(reference), 768)
                    grades[role] = row['parsed']
                hashes[rating.relative_to(folder).as_posix()] = sha256(rating)
            latencies = [answer.get(k) for k in ('elapsed_s', 'method_retrieval_elapsed_s', 'shared_graph_retrieval_elapsed_s')]
            record['scores'][method] = {**citation_scores(parsed, evidence, reference, sources),
                **rubric_scores(parsed, reference, grades), 'answer_failed': parsed is None,
                'reader_elapsed_s': answer.get('elapsed_s'),
                'logical_retrieval_and_reader_s': sum(latencies) if all(isinstance(v, (int, float)) for v in latencies) else None,
                'recorded_grade_slots': len(grades)}
        records.append(record)
    planned_answers = 70 * len(spec['methods'])
    answer_outcomes = sum(len(r['scores']) for r in records)
    grade_outcomes = sum(s['recorded_grade_slots'] for r in records for s in r['scores'].values())
    complete = answer_outcomes == planned_answers and grade_outcomes == planned_answers * 2
    report = {'id': folder.name, 'complete': complete, 'answer_outcomes': answer_outcomes, 'planned_answers': planned_answers,
              'grade_outcomes': grade_outcomes, 'planned_grade_slots': planned_answers * 2,
              'answerable_silver_questions': sum(not r['expected_refusal'] for r in records),
              'separate_scope_refusal_questions': sum(r['expected_refusal'] for r in records),
              'methods': aggregate(records, spec['methods']), 'types': dict(Counter(r['type'] for r in records)),
              'per_question': records, 'verified_raw_result_sha256': hashes,
              'metric_scope': 'Autonomous same-model OCR-Silver point/source agreement and separate exact-page availability refusals; not expert semantic accuracy or general unknown-question refusal',
              'human_gold': False, 'independent_cross_domain_effect_confirmed': False,
              'uncertainty_scope': 'Descriptive Silver transfer only; shared lecture/evidence and correlated judges preclude an independent Gold significance claim',
              'latency_scope': 'Reader wall time and logical retrieval+reader shown separately; native retrieval is precomputed once per question and shared by graph method slots; actual token costs use persistent deduplicated ledgers',
              'usage_by_phase': {'label_generation_and_review': ledger_usage(root / spec['cohort_folder'] / 'inference'),
                                 'index_retrieval_and_answers': ledger_usage(folder / 'inference'),
                                 'anonymous_grading': ledger_usage(folder / 'grading/inference')},
              'code_sha256': sha256(Path(__file__)), 'new_model_requests': 0, 'paid_api_requests': 0, 'checked_at': now()}
    write_json(folder / 'course_analysis.json', report)
    write_json(root / 'research/completion/course_transfer_results.json', report)
    return report


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    value = recompute()
    print(json.dumps({key: value[key] for key in ('id', 'complete', 'answer_outcomes', 'grade_outcomes')}))
