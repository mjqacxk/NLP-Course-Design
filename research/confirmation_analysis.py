"""Offline reconstruction of independent answers, receipts and cluster statistics."""

import argparse
import json
import sqlite3
import zipfile
from collections import Counter
from contextlib import closing
from pathlib import Path

import numpy as np

from research.confirmation_acquisition import read
from research.confirmation_study import prepare, reader_request
from research.evidence_selector import normalize
from research.hotpot_qa_core import official_metrics
from research.local_qa_study import parse, score_answer
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.shared_graph_analysis import ABLATIONS, COMPARISONS, holm, paired
from research.two_wiki_metrics import load_aliases, score as wiki_score


def ledger_usage(folder):
    """Keep observed successful tokens distinct from conservative reservations."""
    path = (Path(folder) / 'ledger.sqlite').resolve()
    if not path.exists():
        return {'ledger_present': False, 'paid_api_requests': 0}
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        groups = [{'kind': kind, 'state': state, 'requests': n, 'input_tokens_charged': i, 'output_tokens_charged': o}
                  for kind, state, n, i, o in db.execute('SELECT kind,state,count(*),sum(input_reserve),sum(output_reserve) FROM requests GROUP BY kind,state ORDER BY kind,state')]
    return {'ledger_present': True, 'requests': sum(row['requests'] for row in groups),
            'input_tokens_charged': sum(row['input_tokens_charged'] for row in groups),
            'output_tokens_charged': sum(row['output_tokens_charged'] for row in groups),
            'successful_input_tokens': sum(row['input_tokens_charged'] for row in groups if row['state'] == 'success'),
            'successful_output_tokens': sum(row['output_tokens_charged'] for row in groups if row['state'] == 'success'),
            'request_groups': groups, 'caps': read(Path(folder) / 'caps.json'), 'paid_api_requests': 0}


def verified_outcome(path, folder, sources, *, secondary=False):
    row = read(path)
    payload = row.get('payload')
    if payload is None:
        if row.get('parsed') is not None or not row.get('error'):
            raise ValueError('An outcome without evidence must retain its failure')
        if secondary:
            primary = folder / 'primary' / path.name
            if sha256(primary) != row['primary_sha256'] or read(primary).get('payload') is not None:
                raise ValueError('A secondary missing-evidence failure differs from its primary origin')
        return row, None, []
    if content_hash(payload) != row['payload_sha256']:
        raise ValueError('Independent answer evidence changed')
    indexed = {value['source_index']: value for value in sources.values()}
    for evidence in payload['evidence']:
        parts = evidence['id'].split(':')
        if len(parts) != 2 or not parts[0].startswith('S'):
            raise ValueError('Unrecognized independent original sentence identity')
        original = indexed.get(int(parts[0][1:]))
        index = evidence['sentence_index']
        if (not original or not isinstance(index, int) or not 0 <= index < len(original['sentences'])
                or parts[1] != str(index) or evidence['title'] != original['title']
                or evidence['text'] != original['sentences'][index] or evidence['document_id'] != original['origin_id']):
            raise ValueError('Independent citation is not its frozen original sentence')
    parsed = None
    if 'raw_answer' in row:
        _, _, endpoint, body = reader_request(payload, secondary)
        key = content_hash([endpoint, body])
        bank = folder / ('secondary_inference' if secondary else 'inference')
        receipt = bank / 'requests' / (key + '.json')
        if row.get('answer_receipt') != receipt.name or sha256(receipt) != row['answer_receipt_sha256']:
            raise ValueError('Independent answer lacks its exact raw receipt')
        with closing(sqlite3.connect((bank / 'ledger.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
            recorded = db.execute('SELECT state,receipt_sha256 FROM requests WHERE id=?', (key,)).fetchone()
        if recorded != ('success', sha256(receipt)):
            raise ValueError('Independent answer receipt is not a successful charged request')
        raw = read(receipt)
        if raw['request_json'] != body or raw['response_json']['choices'][0]['message']['content'] != row['raw_answer']:
            raise ValueError('Independent model response or prompt differs from the original receipt')
        try:
            parsed = parse(row['raw_answer'], payload['evidence'])
        except ValueError:
            if not row.get('error') or row['parsed'] is not None:
                raise
        if parsed != row['parsed']:
            raise ValueError('Independent parsed answer differs from the raw response')
    elif row.get('parsed') is not None or not row.get('error'):
        raise ValueError('A missing raw answer cannot be counted as successful')
    if secondary:
        primary = folder / 'primary' / path.name
        if sha256(primary) != row['primary_sha256'] or read(primary).get('payload') != payload:
            raise ValueError('The secondary reader did not receive the identical primary evidence')
    return row, parsed, payload['evidence']


def score_row(parsed, evidence, reference, source, *, evaluator=None, aliases=None):
    by_id = {e['id']: (e['title'], e['sentence_index']) for e in evidence}
    cited = {by_id[key] for key in parsed['citations']} if parsed else set()
    if source == 'hotpotqa':
        result = score_answer(parsed, evidence, reference, evaluator)
    else:
        result = wiki_score(parsed['answer'] if parsed else '', list(cited),
            {**reference, 'answer': reference['reference_answer']}, aliases, evaluator=evaluator)
    gold = {tuple(item) for item in reference['supporting_facts']}
    result.update(support_precision=result.get('support_precision', len(cited & gold) / len(cited) if cited else 0.),
                  provided_support_recall=len(set(by_id.values()) & gold) / len(gold),
                  complete_source_hit=float(set(reference['gold_documents']) <= {e['title'] for e in evidence}),
                  citation_identity_valid=parsed is not None)
    return result


def effect_checks(records, complete):
    primary = {name: paired(records, 'candidate', name, 'answer_f1') for name in COMPARISONS}
    citation = {name: paired(records, 'candidate', name, 'support_f1') for name in COMPARISONS}
    ablations = {name: paired(records, 'candidate', name, 'answer_f1') for name in ABLATIONS}
    corrected = holm({name: value['permutation_p_two_sided'] for name, value in ablations.items()
                      if value['permutation_p_two_sided'] is not None})
    for name, value in ablations.items():
        value['holm_adjusted_p'] = corrected.get(name)
    answer_pass = all(v['ci97_5'] and v['ci97_5'][0] > 0 for v in primary.values())
    magnitude_pass = primary['official']['mean_difference'] is not None and primary['official']['mean_difference'] >= .02
    citation_pass = all(v['ci97_5'] and v['ci97_5'][0] > -.02 for v in citation.values())
    mechanism_pass = any(v['mean_difference'] is not None and v['mean_difference'] > 0
                         and v['holm_adjusted_p'] is not None and v['holm_adjusted_p'] < .05 for v in ablations.values())
    return {'primary_comparisons': primary, 'citation_support_noninferiority': {'margin': -.02, 'pairs': citation},
            'mechanism_ablations': ablations,
            'within_cohort_effect_conditions_met': bool(complete and answer_pass and magnitude_pass and citation_pass and mechanism_pass),
            'independent_effect_confirmed': False,
            'global_claim_gate': 'Primary, external, second-reader and course results must all be reported before concluding the research goal'}


def recompute(source, *, secondary=False, root=ROOT):
    root = Path(root)
    folder, spec, _, sources = prepare(source, root)
    cohort = root / spec['cohort_folder']
    references = read(cohort / 'references.json')
    questions = [q for q in read(folder / 'questions.json') if not secondary or q['id'] in spec['secondary_subset_ids']]
    if source == 'hotpotqa':
        metadata = read(root / 'research/hotpot_model_pilot/evaluator-source.json')
        evaluator = official_metrics(root / 'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py', metadata['sha256'])
        aliases = None
    else:
        from research.two_wiki_metrics import official_functions
        resource = read(root / 'research/completion/secondary_benchmark_resources.json')
        archive = root / resource['folder'] / 'data_ids_april7.zip'
        if sha256(archive) != resource['files']['data_ids_april7.zip']:
            raise ValueError('Original external aliases archive changed')
        with zipfile.ZipFile(archive) as original, original.open('id_aliases.json') as lines:
            aliases = load_aliases(lines)
        evaluator = official_functions(root / resource['folder'] / '2wikimultihop_evaluate_v1.1.py')
    paths = {q['id'] + '-' + m + '.json' for q in questions for m in spec['methods']}
    actual = list((folder / ('secondary' if secondary else 'primary')).glob('*.json'))
    if any(path.name not in paths for path in actual):
        raise ValueError('An unplanned question or method outcome was found')
    records, hashes, failures = [], {}, Counter()
    for question in questions:
        reference = references[question['id']]
        record = {'id': question['id'], 'type': question['type'], 'domain': source,
                  'gold_documents': sorted({normalize(title) for title in reference['gold_documents']}), 'scores': {}}
        for method in spec['methods']:
            path = folder / ('secondary' if secondary else 'primary') / (question['id'] + '-' + method + '.json')
            if not path.exists():
                continue
            row, parsed, evidence = verified_outcome(path, folder, sources, secondary=secondary)
            if row['question_id'] != question['id'] or row['method'] != method or row.get('payload', {}).get('question', question['question']) != question['question']:
                raise ValueError('Independent result identity or original question differs')
            record['scores'][method] = score_row(parsed, evidence, reference, source, evaluator=evaluator, aliases=aliases)
            timing = [row.get(key) for key in ('elapsed_s', 'method_retrieval_elapsed_s', 'shared_graph_retrieval_elapsed_s')]
            record['scores'][method].update(reader_elapsed_s=timing[0], logical_retrieval_reader_s=sum(timing) if all(isinstance(v, (int, float)) for v in timing) else None)
            failures[method] += parsed is None
            hashes[path.name] = sha256(path)
        records.append(record)
    complete = len(actual) == len(paths)
    metrics = ('answer_em', 'answer_f1', 'support_f1', 'support_precision', 'provided_support_recall', 'complete_source_hit')
    methods = {}
    for method in spec['methods']:
        rows = [r['scores'][method] for r in records if method in r['scores']]
        methods[method] = {'planned': len(questions), 'outcomes': len(rows), 'failures': failures[method],
                           'means_completed': {key: float(np.mean([r[key] for r in rows])) if rows else None for key in metrics}}
        methods[method]['latency_means_s'] = {key: float(np.mean(values)) if (values := [r[key] for r in rows if r[key] is not None]) else None
                                            for key in ('reader_elapsed_s', 'logical_retrieval_reader_s')}
    report = {'id': folder.name, 'source': source, 'reader': 'secondary' if secondary else 'primary',
              'questions': len(questions), 'outcomes': len(actual), 'planned': len(paths), 'complete': complete,
              'methods': methods, 'per_question_scores': records, 'raw_result_hashes': hashes,
              'usage': ledger_usage(folder / ('secondary_inference' if secondary else 'inference')),
              'latency_scope': 'Observed reader time with cache reuse; logical retrieval+reader includes one shared native retrieval per graph slot; actual requests counted once in the ledger',
              **effect_checks(records, complete), 'analysis_source_sha256': sha256(Path(__file__)),
              'new_model_requests': 0, 'paid_api_requests': 0, 'checked_at': now()}
    write_json(folder / ('secondary_analysis.json' if secondary else 'primary_analysis.json'), report)
    write_json(root / 'research/completion' / ('confirmation_' + source + ('_secondary' if secondary else '') + '_analysis.json'), report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=('hotpotqa', '2wikimultihopqa'))
    parser.add_argument('--secondary', action='store_true')
    args = parser.parse_args()
    result = recompute(args.source, secondary=args.secondary)
    print(json.dumps({key: result[key] for key in ('id', 'complete', 'outcomes', 'planned', 'within_cohort_effect_conditions_met')}))
