"""Freeze and audit public reference sets without a human approval bottleneck."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

import httpx

from backend.config import ROOT
from research.evidence_selection_study import normalized
from research.evidence_selector import normalize
from research.hotpot_model_pilot import now, write_json
from research.local_evidence import METHODS, pack
from research.paper_protocol import content_hash
from research.public_benchmark import sha256

CODE = ('research/autonomous_dataset.py', 'research/local_evidence.py', 'research/local_qa_study.py',
        'research/autonomous_course_review.py', 'research/local_runtime.py', 'research/evidence_selector.py',
        'research/evidence_selection_study.py', 'research/hotpot_qa_core.py', 'research/hotpot_model_analysis.py',
        'research/lexical_study.py', 'research/public_benchmark.py', 'research/paper_protocol.py',
        'research/stage6/materials.json', 'research/rectification/question_audit.json',
        'research/rectification/review_suggestions_v2.json',
        'research/sources/HotpotQA-reference/hotpot_evaluate_v1.py', 'research/hotpot_model_pilot/evaluator-source.json')


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def previous_files(root, exclude_id=None):
    result = []
    old = Path(root) / 'data/evidence_selection/c8cd822622d18ebec53db450/inputs'
    result += sorted(old.glob('*-pages/*.body.json'))
    old = Path(root) / 'data/hotpot_model_pilots/fcf7d7f33ad62b1aed4a9518/inputs'
    result += sorted(old.glob('*.json'))
    for path in sorted((Path(root) / 'data/local_research').glob('*/inputs/*/*.json')):
        if path.relative_to(Path(root) / 'data/local_research').parts[0] != exclude_id:
            result.append(path)
    return [path for path in result if not path.name.endswith('.metadata.json')]


def freeze(root=ROOT):
    root = Path(root)
    spec = {'config': read(root / 'research/configs/autonomous_local_v1.json'),
            'runtime': read(root / 'data/local_runtime/runtime_spec.json'),
            'code_sha256': {name: sha256(root / name) for name in CODE},
            'previous_source_sha256': {path.relative_to(root).as_posix(): sha256(path) for path in previous_files(root)}}
    # Mutable install completion metadata does not change inference identity.
    spec['runtime'].pop('installed_files', None)
    spec['runtime'].pop('weights_sha256_verified', None)
    ident = content_hash(spec)[:24]
    folder = root / 'data/local_research' / ident
    protocol = {'id': ident, 'spec': spec, 'frozen_at': now(), 'paid_api_requests': 0}
    if (folder / 'protocol.json').exists():
        protocol = read(folder / 'protocol.json')
        if protocol['spec'] != spec:
            raise ValueError('Frozen autonomous protocol changed')
    else:
        write_json(folder / 'protocol.json', protocol)
    write_json(root / 'research/local_study/protocol.json', protocol)
    return folder, protocol


def validate(root, folder):
    protocol = read(folder / 'protocol.json')
    if content_hash(protocol['spec'])[:24] != protocol['id']:
        raise ValueError('Autonomous study identity mismatch')
    amendment_path = folder / 'code_amendment.json'
    amendment = read(amendment_path) if amendment_path.exists() else {}
    if amendment and (amendment.get('protocol_sha256') != sha256(folder / 'protocol.json')
                      or amendment.get('candidate_parameters_changed') is not False):
        raise ValueError('Invalid data-integrity repair amendment')
    expected_files = {**protocol['spec']['code_sha256'], **protocol['spec']['previous_source_sha256']}
    expected_files.update(amendment.get('corrected_code_sha256', {}))
    for name, expected in expected_files.items():
        if sha256(Path(root) / name) != expected:
            raise ValueError('Frozen study input changed: ' + name)
    return protocol


def prior_identities(root, exclude_id=None):
    titles, questions, ids = set(), set(), set()
    for path in previous_files(root, exclude_id):
        for entry in read(path)['rows']:
            row = entry['row']
            titles.update(normalize(title) for title in row['context']['title'])
            questions.add(normalize(row['question']))
            ids.add(row['id'])
    return titles, questions, ids


def fetch(folder, protocol, phase):
    config = protocol['spec']['config']
    cohort, dataset = config['sampling'][phase], config['dataset']
    exposure = folder / (phase + '_access.json')
    if not exposure.exists():
        write_json(exposure, {'first_access_attempt': now(), 'protocol_id': protocol['id'],
                              'frozen_protocol_sha256': sha256(folder / 'protocol.json'), 'source_range': cohort})
    rows, sources = [], []
    for offset in range(cohort['start'], cohort['stop'], 100):
        path = folder / 'inputs' / phase / f'{offset}.json'
        meta_path = path.with_suffix('.metadata.json')
        url = 'https://datasets-server.huggingface.co/rows?' + urlencode({'dataset': dataset['repository'],
              'config': dataset['config'], 'split': dataset['split'], 'offset': offset, 'length': 100})
        if not path.exists():
            for attempt in range(2):
                try:
                    with httpx.Client(timeout=40, follow_redirects=True) as client:
                        response = client.get(url)
                        response.raise_for_status()
                    if response.headers.get('x-revision') != dataset['revision']:
                        raise ValueError('Public dataset revision changed')
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(response.content)
                    write_json(meta_path, {'url': url, 'revision': dataset['revision'], 'sha256': sha256(path), 'retrieved_at': now()})
                    break
                except httpx.HTTPError:
                    if attempt:
                        raise
                    time.sleep(1)
        meta = read(meta_path)
        if meta['sha256'] != sha256(path) or meta['url'] != url or meta['revision'] != dataset['revision']:
            raise ValueError('Cached public data identity differs')
        payload = read(path)
        if (payload.get('partial') or payload['num_rows_total'] != dataset['total']
                or [row['row_idx'] for row in payload['rows']] != list(range(offset, offset + 100))
                or any(row.get('truncated_cells') for row in payload['rows'])):
            raise ValueError('Partial or truncated public data')
        rows.extend(entry['row'] for entry in payload['rows'])
        sources.append(meta)
        print(json.dumps({'phase': phase, 'source_rows': len(rows), 'paid_requests': 0}), flush=True)
    write_json(folder / (phase + '_sources.json'), sources)
    return rows


def select(rows, *, count, blocked_titles, blocked_questions, blocked_ids, seed):
    selected, excluded = [], []
    for row in sorted(rows, key=lambda row: hashlib.sha256((seed + row['id']).encode()).hexdigest()):
        try:
            value = normalized(row)
        except ValueError:
            excluded.append({'id': row['id'], 'reason': 'invalid_public_support_locator_or_duplicate_title'})
            continue
        reason = ('previous_question' if row['id'] in blocked_ids or normalize(row['question']) in blocked_questions
                  else 'shared_candidate_source' if any(normalize(doc['title']) in blocked_titles for doc in value['documents'])
                  else 'invalid_answer' if not isinstance(row.get('answer'), str) or not row['answer'].strip()
                  else None)
        if reason:
            excluded.append({'id': row['id'], 'reason': reason})
        elif len(selected) < count:
            selected.append({**value, 'reference_answer': row['answer'],
                             'reference_origin': 'publisher_human_annotation', 'reviewer_kind': 'autonomous_integrity_audit'})
    if len(selected) != count:
        raise ValueError(f'Insufficient disjoint public questions: {len(selected)}/{count}')
    return selected, excluded


def qa_ids(rows, quotas, seed):
    result = []
    for kind, count in quotas.items():
        candidates = sorted((row for row in rows if row['type'] == kind), key=lambda row: content_hash([seed, row['id']]))
        if len(candidates) < count:
            raise ValueError('Insufficient prespecified QA question types')
        result += [row['id'] for row in candidates[:count]]
    return result


def prepare(root=ROOT, folder=None):
    if folder is None:
        folder, protocol = freeze(root)
    else:
        protocol = validate(root, folder)
    if (folder / 'dataset_manifest.json').exists():
        verify_dataset(root, folder)
        return folder, protocol
    config = protocol['spec']['config']
    titles, questions, ids = prior_identities(root, protocol['id'])
    manifests = {}
    for phase in ('validation', 'test'):
        raw = fetch(folder, protocol, phase)
        rows, excluded = select(raw, count=config['sampling'][phase]['count'], blocked_titles=titles,
                                blocked_questions=questions, blocked_ids=ids, seed=config['sampling']['seed'])
        references = {row['id']: {key: row[key] for key in ('reference_answer', 'gold_documents', 'supporting_facts', 'reference_origin')} for row in rows}
        model_inputs = [{key: row[key] for key in ('id', 'question', 'type', 'level', 'documents')} for row in rows]
        write_json(folder / phase / 'questions.json', model_inputs)
        write_json(folder / phase / 'references.json', references)
        write_json(folder / phase / 'exclusions.json', excluded)
        subset = qa_ids(rows, config['local_generation'][phase + '_qa'], config['sampling']['seed'])
        write_json(folder / phase / 'qa_ids.json', subset)
        manifests[phase] = {'questions': len(rows), 'types': dict(Counter(row['type'] for row in rows)),
                            'qa_questions': len(subset), 'excluded': len(excluded), 'reference_origin': 'publisher_human_annotation',
                            'automatic_checks': ['complete_source', 'valid_sentence_locators', 'nonempty_reference', 'previous_source_disjointness', 'separate_question_ids'],
                            'files': {name: sha256(folder / phase / name) for name in ('questions.json', 'references.json', 'exclusions.json', 'qa_ids.json')}}
        titles.update(normalize(doc['title']) for row in rows for doc in row['documents'])
        questions.update(normalize(row['question']) for row in rows)
        ids.update(row['id'] for row in rows)
    manifest = {'id': protocol['id'], 'frozen_at': now(), 'cohorts': manifests, 'paid_requests': 0,
                'human_course_approvals_modified': False, 'test_is_public_validation_subset': True,
                'local_exposure_note': 'All downloaded rows count as exposed; future experiments must exclude the full accessed ranges.'}
    write_json(folder / 'dataset_manifest.json', manifest)
    verify_dataset(root, folder)
    write_json(Path(root) / 'research/local_study/dataset_status.json', manifest)
    return folder, protocol


def verify_dataset(root, folder):
    protocol = validate(root, folder)
    manifest = read(folder / 'dataset_manifest.json')
    if manifest['id'] != protocol['id']:
        raise ValueError('Dataset manifest belongs to another protocol')
    groups = []
    for phase, cohort in manifest['cohorts'].items():
        for name, expected in cohort['files'].items():
            if sha256(folder / phase / name) != expected:
                raise ValueError('Frozen dataset changed: ' + phase + '/' + name)
        qs = read(folder / phase / 'questions.json')
        refs = read(folder / phase / 'references.json')
        if len(qs) != cohort['questions'] or len({q['id'] for q in qs}) != len(qs):
            raise ValueError('Duplicate or missing questions')
        for q in qs:
            by_title = {doc['title']: doc for doc in q['documents']}
            for title, index in refs[q['id']]['supporting_facts']:
                if title not in by_title or not 0 <= index < len(by_title[title]['sentences']):
                    raise ValueError('Invalid reference evidence locator')
        groups.append({normalize(doc['title']) for q in qs for doc in q['documents']})
    if groups[0] & groups[1]:
        raise ValueError('Validation and test source overlap')
    return manifest


def retrieval_study(root, folder):
    protocol = validate(root, folder)
    verify_dataset(root, folder)
    report = {'id': protocol['id'], 'scope': 'sentence evidence component; no graph extraction or generation', 'paid_requests': 0, 'phases': {}}
    for phase in ('validation', 'test'):
        questions = read(folder / phase / 'questions.json')
        refs = read(folder / phase / 'references.json')
        rows = []
        for question in questions:
            reference = refs[question['id']]
            gold = {tuple(value) for value in reference['supporting_facts']}
            for method in METHODS:
                evidence, meta = pack(question['question'], question['documents'], method,
                                      protocol['spec']['config']['local_generation']['token_cap'],
                                      reference['supporting_facts'] if method == 'oracle_support' else None)
                predicted = {(row['title'], row['sentence_index']) for row in evidence}
                tp = len(gold & predicted)
                rows.append({'id': question['id'], 'type': question['type'], 'domain': 'hotpotqa', 'method': method,
                             'gold_documents': reference['gold_documents'], 'evidence': evidence, 'meta': meta,
                             'supporting_sentence_recall': tp / len(gold), 'joint_source_hit': float(set(reference['gold_documents']) <= set(meta['source_ids'])),
                             'selected_sentences': len(predicted)})
        write_json(folder / phase / 'retrieval.json', rows)
        report['phases'][phase] = {'n': len(questions), 'methods': {method: {
            key: sum(row[key] for row in rows if row['method'] == method) / len(questions)
            for key in ('supporting_sentence_recall', 'joint_source_hit', 'selected_sentences')} for method in METHODS}}
    write_json(folder / 'retrieval_summary.json', report)
    write_json(Path(root) / 'research/local_study/retrieval_status.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'verify', 'retrieval'))
    parser.add_argument('--id')
    args = parser.parse_args()
    if args.id and (len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id)):
        parser.error('Exact local study ID required')
    if args.command == 'prepare':
        folder, protocol = prepare(folder=ROOT / 'data/local_research' / args.id if args.id else None)
        print(json.dumps({'id': protocol['id'], 'folder': str(folder)}, ensure_ascii=False))
    else:
        if not args.id or len(args.id) != 24 or any(c not in '0123456789abcdef' for c in args.id):
            parser.error('Exact local study ID required')
        folder = ROOT / 'data/local_research' / args.id
        print(json.dumps(verify_dataset(ROOT, folder) if args.command == 'verify' else retrieval_study(ROOT, folder), ensure_ascii=False))


if __name__ == '__main__':
    main()
