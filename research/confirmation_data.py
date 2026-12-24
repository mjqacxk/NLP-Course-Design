"""Prospective confirmation gates and source-disjoint public cohort selection."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import tiktoken

from research.evidence_selection_study import normalized
from research.evidence_selector import normalize
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.shared_graph_analysis import DRAWS, SEED, planning_simulation, recompute
from research.shared_graph_dataset import NearQuestions
from research.validation_normalization import canonical_text

ANALYSIS_RULES = {'two_primary_comparisons': ['candidate-vs-official', 'candidate-vs-simple_title'],
                  'primary_metric': 'answer_f1', 'paired_cluster': 'connected original supporting-source components',
                  'primary_interval_confidence': .975, 'draws': DRAWS, 'seed': SEED,
                  'minimum_observed_gain_vs_official': .02, 'both_primary_lower_bounds_must_exceed': 0,
                  'citation_noninferiority_margin': -.02, 'mechanism_correction': 'Holm across3 ablations',
                  'power_planning_effect': .05, 'power_planning': '80% normal approximation from validation source-cluster resampling; not a guarantee',
                  'minimum_questions': 500, 'maximum_questions_without_new_protocol': 2000,
                  'final_test_used_for_parameter_selection': False}


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def freeze_analysis(root=ROOT):
    root = Path(root)
    pointer = read(root / 'research/completion/validation_study_pointer.json')
    folder = root / pointer['folder']
    target = root / 'research/completion/validation_analysis_protocol.json'
    spec = {'study_id': pointer['id'], 'study_protocol_sha256': sha256(folder / 'protocol.json'),
            'analysis_source_sha256': sha256(root / 'research/shared_graph_analysis.py'),
            'confirmation_source_sha256': sha256(Path(__file__)), 'rules': ANALYSIS_RULES}
    if target.exists():
        value = read(target)
        if value['spec'] != spec:
            raise ValueError('Prospective validation analysis or confirmation-selection rules changed')
        return value
    if list((folder / 'results').glob('*.json')):
        raise ValueError('Analysis must be frozen before any validation answers, never backdated')
    value = {'id': content_hash(spec)[:24], 'spec': spec, 'frozen_at': now(),
             'validation_answers_at_freeze': 0, 'final_test_accessed': False, 'model_requests': 0}
    write_json(target, value)
    return value


def require_validation(root=ROOT):
    root = Path(root)
    pointer = read(root / 'research/completion/validation_study_pointer.json')
    status = read(root / 'research/completion/validation_study_status.json')
    folder = root / pointer['folder']
    if (status.get('id') != pointer['id'] or not status.get('complete') or status.get('outcomes') != 1800
            or len(list((folder / 'results').glob('*.json'))) != 1800):
        raise ValueError('Complete all200 validation questions and1800 fixed method outcomes before final test preparation')
    frozen = read(root / 'research/completion/validation_analysis_protocol.json')
    if (frozen['spec']['study_id'] != pointer['id']
            or frozen['spec']['study_protocol_sha256'] != sha256(folder / 'protocol.json')
            or frozen['spec']['analysis_source_sha256'] != sha256(root / 'research/shared_graph_analysis.py')
            or frozen['spec']['confirmation_source_sha256'] != sha256(Path(__file__))):
        raise ValueError('Frozen validation analysis provenance changed')
    return folder, frozen


def choose_sample_size(records, *, minimum=500, maximum=2000, resolution=.05):
    initial = planning_simulation(records, target=minimum)
    if not initial.get('ready'):
        raise ValueError('Validation source clusters are insufficient for pre-test power planning')
    mde = max(row['approximate_mde80'] for row in initial['scenarios'].values())
    needed = max(minimum, math.ceil(minimum * (mde / resolution) ** 2))
    needed += needed % 2
    if needed > maximum:
        raise ValueError(f'Projected need{needed} exceeds the prespecified{maximum}; freeze a new resource/claim protocol before any final test access')
    return needed, planning_simulation(records, target=needed)


def freeze_candidate(root=ROOT):
    root = Path(root)
    folder, frozen = require_validation(root)
    # Recompute all scores from actual responses, original sentences and labels;
    # a summary flag alone never opens a new test set.
    analysis = recompute(folder, role='validation')
    if not analysis['complete'] or analysis['questions'] != 200 or analysis['outcomes'] != 1800:
        raise ValueError('The complete original validation result grid could not be reconstructed')
    target, power = choose_sample_size(analysis['per_question_scores'])
    code = read(folder / 'protocol.json')['spec']['code_sha256']
    if any(sha256(root / name) != expected for name, expected in code.items()):
        raise ValueError('The candidate being selected differs from its actual validation implementation')
    mechanism = read(root / 'research/completion/candidate_mechanism_spec.json')
    if mechanism['source_sha256'] != code['research/graph_evidence_selection.py']:
        raise ValueError('Candidate mathematical description differs from the validated source')
    spec = {'role': 'prospective independent confirmation, not an achieved-effect result', 'selected_method': 'candidate',
            'validation_study_id': folder.name, 'validation_protocol_sha256': sha256(folder / 'protocol.json'),
            'validation_analysis_protocol_sha256': sha256(root / 'research/completion/validation_analysis_protocol.json'),
            'validated_result_hashes': analysis['raw_result_hashes'], 'code_sha256': code,
            'mechanism_sha256': sha256(root / 'research/completion/candidate_mechanism_spec.json'),
            'reader': read(folder / 'protocol.json')['spec']['reader'],
            'model': read(folder / 'protocol.json')['spec']['model'],
            'embedding': read(folder / 'protocol.json')['spec']['embedding'],
            'rules': frozen['spec']['rules'], 'questions': target, 'per_type': target // 2,
            'pre_test_power': power, 'analysis_only_uses_validation': True,
            'core_methods': ['official', 'simple_title', 'candidate', 'without_disambiguation', 'without_bridge',
                             'without_provenance', 'bm25', 'bge', 'hyde'],
            'external_benchmark_questions': 200, 'external_type_quotas': {'comparison': 50, 'inference': 50,
                'compositional': 50, 'bridge_comparison': 50},
            'second_model_subsample_questions': 200, 'course_answerable_silver': 50, 'course_refusal_separate': 20,
            'sampling_seed': 'source-disjoint-confirmation-v1', 'near_question_trigram_jaccard': .85,
            'whole_passage_max_cl100k_tokens': 1000, 'paid_api_request_cap': 0}
    value = {'id': content_hash(spec)[:24], 'spec': spec, 'frozen_at': now(), 'final_test_accessed': False,
             'independent_effect_confirmed': False, 'model_requests': 0}
    output = root / 'research/completion/independent_confirmation_protocol.json'
    if output.exists():
        previous = read(output)
        if previous['spec'] != spec:
            raise ValueError('The selected final candidate or planned test size is already frozen')
        return previous
    write_json(output, value)
    write_json(root / 'data/reproduction_local/confirmation_protocols' / value['id'] / 'protocol.json', value)
    return value


def paragraph_identity(sentences):
    return content_hash(normalize(canonical_text(' '.join(sentences))))


class HistoricalExposure:
    def __init__(self, rows):
        self.ids, self.questions, self.titles, self.paragraphs = set(), set(), set(), set()
        self.near = NearQuestions()
        self.rows = 0
        for row in rows:
            self.rows += 1
            ident = row.get('id', row.get('_id'))
            self.ids.add(ident)
            self.questions.add(normalize(row['question']))
            self.near.add(row['question'])
            context = row['context']
            context = zip(context['title'], context['sentences']) if isinstance(context, dict) else context
            for title, sentences in context:
                self.titles.add(normalize(canonical_text(title)))
                self.paragraphs.add(paragraph_identity(sentences))

    def reason(self, row):
        if row['id'] in self.ids or normalize(row['question']) in self.questions:
            return 'previous_question'
        if any(normalize(canonical_text(doc['title'])) in self.titles for doc in row['documents']):
            return 'previous_candidate_title'
        if any(paragraph_identity(doc['sentences']) in self.paragraphs for doc in row['documents']):
            return 'previous_candidate_paragraph'
        if self.near.matches(row['question']):
            return 'near_previous_question'
        return None


def select_rows(rows, prior_rows, *, quotas, seed, source='hotpotqa', max_passage_tokens=1000):
    """Selection can read publisher locators, never method outputs or scores."""
    history = HistoricalExposure(prior_rows)
    encoder = tiktoken.get_encoding('cl100k_base')
    eligible, rejected = [], []
    for original in rows:
        ident = original.get('id', original.get('_id'))
        try:
            converted = {**original, 'id': ident, 'level': original.get('level', 'publisher_not_specified'),
                         'type': original['type'].replace('-', '_')}
            row = normalized(converted)
            if not isinstance(ident, str) or not isinstance(original.get('answer'), str) or not original['answer'].strip():
                raise ValueError('Missing publisher identity or answer')
            if len({normalize(canonical_text(doc['title'])) for doc in row['documents']}) != len(row['documents']):
                raise ValueError('Duplicate canonical original context title')
            row['domain'] = source
            reason = history.reason(row)
            if reason is None and row['type'] not in quotas:
                reason = 'unplanned_type'
            if reason is None and any(len(encoder.encode(canonical_text(doc['title'] + '\n' + doc['text']), disallowed_special=())) > max_passage_tokens for doc in row['documents']):
                reason = 'passage_exceeds_whole_source_budget'
            if reason is None:
                reference = {'reference_answer': original['answer'], 'gold_documents': row['gold_documents'],
                             'supporting_facts': row['supporting_facts']}
                if source == '2wikimultihopqa':
                    reference.update({key: original[key] for key in ('answer_id', 'evidences', 'evidences_id')})
                eligible.append({**row, 'reference': reference})
        except (KeyError, TypeError, ValueError):
            reason = 'invalid_original_publisher_structure_or_support'
        if reason:
            rejected.append({'id': ident, 'reason': reason})
    selected, seen_ids, near, title_sentences = [], set(), NearQuestions(), {}
    counts = Counter()
    for row in sorted(eligible, key=lambda value: content_hash([seed, value['id']])):
        if counts[row['type']] >= quotas[row['type']]:
            rejected.append({'id': row['id'], 'reason': 'not_selected_fixed_type_quota'})
            continue
        reason = 'duplicate_selected_id' if row['id'] in seen_ids else 'near_selected_question' if near.matches(row['question']) else None
        for doc in row['documents']:
            key = normalize(canonical_text(doc['title']))
            if key in title_sentences and title_sentences[key] != content_hash(doc['sentences']):
                reason = 'conflicting_original_title_or_sentence_version'
        if reason:
            rejected.append({'id': row['id'], 'reason': reason})
            continue
        selected.append(row)
        seen_ids.add(row['id'])
        near.add(row['question'])
        counts[row['type']] += 1
        title_sentences.update({normalize(canonical_text(doc['title'])): content_hash(doc['sentences']) for doc in row['documents']})
    if any(counts[kind] != required for kind, required in quotas.items()):
        raise ValueError('Insufficient untouched source-disjoint rows; quotas stay fixed: ' + json.dumps({'required': quotas, 'found': counts}))
    return selected, rejected, {'prior_accessed_rows': history.rows, 'accessed_candidate_rows': len(rows),
                                'eligible_types': dict(Counter(row['type'] for row in eligible)), 'selected_types': dict(counts),
                                'all_rejected_candidate_rows_remain_exposed': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze-analysis', 'freeze-candidate', 'status'))
    args = parser.parse_args()
    if args.command == 'freeze-analysis':
        value = freeze_analysis()
    elif args.command == 'freeze-candidate':
        value = freeze_candidate()
    else:
        try:
            folder, _ = require_validation()
            value = {'ready_for_candidate_freeze': True, 'validation_study_id': folder.name, 'final_test_accessed': False}
        except ValueError as error:
            value = {'ready_for_candidate_freeze': False, 'reason': str(error), 'final_test_accessed': False}
    print(json.dumps(value, ensure_ascii=False))


if __name__ == '__main__':
    main()
