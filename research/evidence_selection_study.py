"""Freeze, download and validate an evidence selector on public HotpotQA. No model APIs."""

import argparse
import hashlib
import json
import platform
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from research.evidence_selector import hotpot_rankings, normalize
from research.lexical_study import source_components
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256, write_json

CODE = ('research/evidence_selector.py', 'research/evidence_selection_study.py', 'research/lexical_study.py',
        'research/paper_protocol.py', 'research/public_benchmark.py')


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def now():
    return datetime.now(timezone.utc).isoformat()


def freeze(root=ROOT):
    root = Path(root)
    config = read(root / 'research/configs/evidence_selection_v1.json')
    if config['parameters'] != {'paragraph_limit': 2, 'bm25_k1': 1.2, 'bm25_b': .75,
                                'title_weight': 3, 'min_title_alias_characters': 3, 'bridge_hops': 1}:
        raise ValueError('Parameters require a matching selector implementation')
    spec = {'config': config, 'code_sha256': {name: sha256(root / name) for name in CODE}}
    ident = content_hash(spec)[:24]
    folder = root / 'data/evidence_selection' / ident
    path = folder / 'protocol.json'
    if path.exists():
        protocol = read(path)
        if protocol['spec'] != spec:
            raise ValueError('Study protocol changed')
    else:
        protocol = {'id': ident, 'spec': spec, 'frozen_at': now(), 'model_requests': 0}
        write_json(path, protocol)
    write_json(root / 'research/evidence_selection/protocol.json', protocol)
    return folder, protocol


def fetch_rows(folder, dataset, split):
    """Read official cached rows only when the response revision exactly matches."""
    item = dataset[split]
    rows, pages = [], []
    for offset in range(0, item['rows'], 100):
        url = 'https://datasets-server.huggingface.co/rows?' + urlencode({
            'dataset': dataset['repository'], 'config': dataset['setting'], 'split': item['split'],
            'offset': offset, 'length': min(100, item['rows'] - offset)})
        body_path = folder / 'inputs' / (split + '-pages') / f'{offset}.body.json'
        meta_path = body_path.with_name(f'{offset}.metadata.json')
        if body_path.exists() and meta_path.exists():
            metadata = read(meta_path)
            if metadata['url'] != url or metadata['revision'] != dataset['revision'] or metadata['sha256'] != sha256(body_path):
                raise ValueError('Cached official rows changed')
        else:
            with urlopen(Request(url, headers={'User-Agent': 'NLP-evidence-selection-study/1'}), timeout=30) as response:
                revision = response.headers.get('x-revision')
                if revision != dataset['revision']:
                    raise ValueError('Dataset server revision differs from pinned public data')
                body = response.read()
            body_path.parent.mkdir(parents=True, exist_ok=True)
            body_path.write_bytes(body)
            metadata = {'url': url, 'revision': revision, 'sha256': sha256(body_path), 'retrieved_at': now()}
            write_json(meta_path, metadata)
        payload = read(body_path)
        if payload.get('partial') or payload['num_rows_total'] != item['expected_total']:
            raise ValueError('Dataset cache partial or split size changed')
        values = payload['rows']
        if [entry['row_idx'] for entry in values] != list(range(offset, min(offset + 100, item['rows']))):
            raise ValueError('Official row offsets incomplete')
        if any(entry.get('truncated_cells') for entry in values):
            raise ValueError('Official rows contain truncated cells')
        rows.extend(entry['row'] for entry in values)
        pages.append(metadata)
        print(json.dumps({'source_rows': split, 'received': len(rows), 'model_requests': 0}), flush=True)
    manifest = {'revision': dataset['revision'], 'row_count': len(rows), 'rows_sha256': content_hash(rows), 'pages': pages}
    write_json(folder / 'inputs' / (split + '-manifest.json'), manifest)
    return rows, manifest


def prepare(root=ROOT):
    folder, protocol = freeze(root)
    fetch_rows(folder, protocol['spec']['config']['dataset'], 'training')
    return folder, protocol


def normalized(row):
    context = row['context']
    if isinstance(context, dict):
        context = list(zip(context['title'], context['sentences']))
    docs = [{'id': title, 'title': title, 'sentences': sentences, 'text': ' '.join(sentences)} for title, sentences in context]
    support = row['supporting_facts']
    if isinstance(support, dict):
        support = list(zip(support['title'], support['sent_id']))
    by_id = {doc['id']: doc for doc in docs}
    if len(by_id) != len(docs) or not support or any(title not in by_id or index < 0 or index >= len(by_id[title]['sentences']) for title, index in support):
        raise ValueError('Duplicate context title or invalid human support locator: ' + row['id'])
    return {'id': row['id'], 'question': row['question'], 'type': row['type'], 'level': row['level'],
            'documents': docs, 'gold_documents': sorted({title for title, _ in support}),
            'supporting_facts': [[title, int(index)] for title, index in support], 'domain': 'hotpotqa'}


def evaluate(rows, folder):
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / 'raw.jsonl'
    expected = content_hash(rows)
    if output.exists():
        summary = read(folder / 'summary.json')
        if summary['input_hash'] != expected or sha256(output) != summary['raw_sha256']:
            raise ValueError('Saved study results or source questions changed')
        return summary, [json.loads(line) for line in output.read_text('utf-8').splitlines()]
    results = []
    for row in rows:
        started = time.perf_counter()
        rankings, trace = hotpot_rankings(row['question'], row['documents'])
        gold = set(row['gold_documents'])
        metrics = {method: {'joint_supporting_paragraph_hit_at_2': float(gold <= set(ranking)),
                            'supporting_paragraph_recall_at_2': len(gold & set(ranking)) / len(gold),
                            'supporting_sentence_recall_from_paragraphs': sum(title in ranking for title, _ in row['supporting_facts']) / len(row['supporting_facts'])}
                   for method, ranking in rankings.items()}
        results.append({'id': row['id'], 'type': row['type'], 'domain': 'hotpotqa', 'question': row['question'],
                        'gold_documents': row['gold_documents'], 'supporting_facts': row['supporting_facts'],
                        'rankings': rankings, 'metrics': metrics, 'selection_trace': trace,
                        'elapsed_s_shared_computation': time.perf_counter() - started})
    temporary = output.with_suffix('.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        for row in results:
            stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    temporary.replace(output)
    summary = {'n': len(rows), 'input_hash': expected, 'raw_sha256': sha256(output),
               'methods': {method: {key: float(np.mean([r['metrics'][method][key] for r in results])) for key in results[0]['metrics'][method]}
                           for method in results[0]['rankings']} if results else {},
               'types': dict(Counter(row['type'] for row in rows))}
    write_json(folder / 'summary.json', summary)
    return summary, results


def comparison(rows, candidate, comparator, config):
    key = 'joint_supporting_paragraph_hit_at_2'
    differences = np.asarray([row['metrics'][candidate][key] - row['metrics'][comparator][key] for row in rows])
    groups = source_components(rows)
    interval = None
    if len(groups) >= 2:
        sums = np.asarray([differences[group].sum() for group in groups])
        sizes = np.asarray([len(group) for group in groups])
        samples = np.random.default_rng(config['seed']).integers(0, len(groups), (config['draws'], len(groups)))
        values = sums[samples].sum(axis=1) / sizes[samples].sum(axis=1)
        interval = np.quantile(values, [.025, .975]).tolist()
    return {'candidate': candidate, 'comparator': comparator, 'n': len(rows), 'clusters': len(groups),
            'mean_difference': float(differences.mean()) if len(rows) else None, 'cluster_ci95': interval,
            'wins': int((differences > 0).sum()), 'ties': int((differences == 0).sum()), 'losses': int((differences < 0).sum())}


def run(root=ROOT):
    folder, protocol = freeze(root)
    config = protocol['spec']['config']
    if (folder / 'result.json').exists():
        result = read(folder / 'result.json')
        for phase in ('development', 'external_validation'):
            manifest = read(folder / phase / 'summary.json')
            if sha256(folder / phase / 'raw.jsonl') != manifest['raw_sha256']:
                raise ValueError('Archived raw result changed')
        publish(root, result)
        return result
    seed = config['selection']['hash_seed']
    def order(row):
        return hashlib.sha256((seed + row['id']).encode()).hexdigest()
    train, train_manifest = fetch_rows(folder, config['dataset'], 'training')
    development = [normalized(row) for row in sorted(train, key=order)[:config['selection']['development']]]
    dev_summary, dev_rows = evaluate(development, folder / 'development')
    write_json(folder / 'development/inputs.json', development)
    lock = {'protocol_id': protocol['id'], 'development_raw_sha256': sha256(folder / 'development/raw.jsonl'),
            'candidate': config['primary_candidate'], 'comparator': config['primary_comparator'], 'frozen_at': now(),
            'parameters_changed_after_development': False}
    if (folder / 'selection.json').exists():
        lock = read(folder / 'selection.json')
    else:
        write_json(folder / 'selection.json', lock)
    exposure = folder / 'validation-exposure.json'
    if not exposure.exists():
        write_json(exposure, {'first_question_access_at': now(), 'protocol_id': protocol['id'],
                             'selection_sha256': sha256(folder / 'selection.json'),
                             'source_identity': content_hash([config['dataset']['repository'], config['dataset']['revision'], config['dataset']['validation']])})
    global_path = Path(root) / 'data/evidence_selection/exposures.json'
    exposures = read(global_path) if global_path.exists() else []
    earlier = [event for event in exposures if event['source_identity'] == read(exposure)['source_identity']
               and event['protocol_id'] != protocol['id']]
    if not any(event['protocol_id'] == protocol['id'] for event in exposures):
        write_json(global_path, exposures + [read(exposure)])
    validation, validation_manifest = fetch_rows(folder, config['dataset'], 'validation')
    known_titles = {normalize(doc['title']) for row in development for doc in row['documents']}
    known_questions = {' '.join(row['question'].casefold().split()) for row in development}
    eligible, excluded = [], []
    for row in sorted(validation, key=order):
        value = normalized(row)
        reason = ('shared_candidate_title_with_development' if any(normalize(doc['title']) in known_titles for doc in value['documents'])
                  else 'identical_question' if ' '.join(value['question'].casefold().split()) in known_questions else None)
        if reason:
            excluded.append({'id': value['id'], 'reason': reason})
        else:
            eligible.append(value)
    external = eligible[:config['selection']['external_validation']]
    if len(external) != config['selection']['external_validation']:
        raise ValueError('Insufficient disjoint external validation questions')
    write_json(folder / 'external_validation/inputs.json', external)
    write_json(folder / 'exclusions.json', excluded)
    ext_summary, ext_rows = evaluate(external, folder / 'external_validation')
    primary = comparison(ext_rows, config['primary_candidate'], config['primary_comparator'], config['uncertainty'])
    result = {'kind': 'independent_public_evidence_selection_component_study', 'state': 'complete', 'protocol_id': protocol['id'],
              'created_at': now(), 'protocol_frozen_at': protocol['frozen_at'], 'selection_frozen_at': lock['frozen_at'],
              'first_validation_access_at': read(exposure)['first_question_access_at'], 'model_requests': 0,
              'development': dev_summary, 'external_validation': ext_summary, 'excluded_validation': len(excluded),
              'development_comparison': comparison(dev_rows, config['primary_candidate'], config['primary_comparator'], config['uncertainty']),
              'primary_comparison': primary, 'fresh_external_within_local_logged_workflow': not earlier,
              'prior_other_study_exposures': len(earlier),
              'component_improvement_supported': bool(not earlier and primary['cluster_ci95'] and primary['cluster_ci95'][0] > 0),
              'by_question_type': {kind: {'n': sum(r['type'] == kind for r in ext_rows),
                                        'primary': comparison([r for r in ext_rows if r['type'] == kind], config['primary_candidate'], config['primary_comparator'], config['uncertainty'])}
                                   for kind in sorted({r['type'] for r in ext_rows})},
              'runtime': {'python': platform.python_version(), 'numpy': np.__version__, 'data_format': 'official_rows_json'},
              'dataset_manifests': {'training': train_manifest, 'validation': validation_manifest},
              'scope': config['interpretation'], 'novel_method_claimed': False, 'course_gold_modified': False,
              'lightrag_end_to_end_improvement_confirmed': False, 'relative_folder': str(folder.relative_to(Path(root))).replace('\\', '/')}
    write_json(folder / 'result.json', result)
    publish(root, result)
    return result


def publish(root, result):
    write_json(Path(root) / 'research/evidence_selection/status.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'download', 'run', 'status'))
    args = parser.parse_args()
    if args.command == 'freeze':
        folder, value = freeze()
        print(json.dumps({'protocol_id': value['id'], 'folder': str(folder), 'frozen_at': value['frozen_at']}))
    elif args.command == 'download':
        prepare()
    elif args.command == 'run':
        value = run()
        print(json.dumps({key: value[key] for key in ('protocol_id', 'development', 'external_validation', 'primary_comparison', 'component_improvement_supported')}, ensure_ascii=False))
    else:
        path = ROOT / 'research/evidence_selection/status.json'
        print(json.dumps(read(path) if path.exists() else {'state': 'not_run', 'model_requests': 0}, ensure_ascii=False))


if __name__ == '__main__':
    main()
