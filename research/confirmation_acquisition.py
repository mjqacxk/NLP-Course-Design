"""Gated, resumable public confirmation acquisition; no model clients."""

import argparse
import json
import shutil
import time
import zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlencode

import httpx

from research.confirmation_data import read, require_validation, select_rows
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reader_confirmation import known_files
from research.reproduction_io import now, write_json
from research.literature_exposure import screen as screen_literature

CODE = ('research/confirmation_acquisition.py', 'research/confirmation_data.py',
        'research/literature_exposure.py',
        'research/confirmation_study.py', 'research/confirmation_analysis.py',
        'research/local_graph_runtime.py', 'research/local_secondary_client.py',
        'research/two_wiki_metrics.py',
        'research/shared_graph_dataset.py', 'research/validation_normalization.py',
        'research/evidence_selection_study.py', 'research/evidence_selector.py')


def candidate(root):
    root = Path(root)
    require_validation(root)
    path = root / 'research/completion/independent_confirmation_protocol.json'
    if not path.exists():
        raise ValueError('Freeze the final candidate and sample size before opening a new public test row')
    value = read(path)
    if content_hash(value['spec'])[:24] != value['id']:
        raise ValueError('The frozen independent-confirmation identity changed')
    if any(sha256(root / name) != expected for name, expected in value['spec']['code_sha256'].items()):
        raise ValueError('The final candidate changed after confirmation was frozen')
    study = root / 'data/reproduction_local/validation' / value['spec']['validation_study_id']
    if any(sha256(study / 'results' / name) != expected for name, expected in value['spec']['validated_result_hashes'].items()):
        raise ValueError('Original validation outcomes changed after candidate selection')
    return value, sha256(path)


def historical_files(root, *, exclude=None):
    root = Path(root)
    files = set(known_files(root))
    files.update((root / 'data/large_local_studies').glob('*/inputs/*/*.json'))
    files.update((root / 'data/reproduction_local/cohorts').glob('*/inputs/*/*.json'))
    files.update((root / 'data/reproduction_local/confirmation_cohorts').glob('*/inputs/*/*.json'))
    files.update((root / 'data/reproduction_local/confirmation_cohorts').glob('*/raw/dev.json'))
    return sorted(path for path in files if not path.name.endswith('.metadata.json')
                  and not (exclude and path.is_relative_to(exclude)))


def prepare(source, root=ROOT):
    root = Path(root)
    if source not in ('hotpotqa', '2wikimultihopqa'):
        raise ValueError('Unplanned independent benchmark source')
    selected, selection_sha = candidate(root)
    dataset = read(root / 'research/configs/large_local_v1.json')['dataset'] if source == 'hotpotqa' else read(root / 'research/completion/secondary_benchmark_resources.json')
    prior = {path.relative_to(root).as_posix(): sha256(path) for path in historical_files(root)}
    literature = root / 'research/completion/related_work/exposed_examples.json'
    # Reusing a prepared cohort must exclude its own accessed candidates from
    # historical contamination checks, while retaining every other exposure.
    pointer = root / 'research/completion' / ('confirmation_' + source + '_pointer.json')
    if pointer.exists():
        folder = root / read(pointer)['folder']
        old = read(folder / 'protocol.json')
        prior = {path.relative_to(root).as_posix(): sha256(path) for path in historical_files(root, exclude=folder)}
        if old['spec']['prior_sources'] != prior:
            raise ValueError('Other data were exposed after the fixed sampling plan; reconcile them before test selection')
    spec = {'role': 'prospective independent public confirmation', 'source': source,
            'candidate_id': selected['id'], 'candidate_protocol_sha256': selection_sha,
            'dataset': dataset, 'prior_sources': prior,
            'literature_exposure_sha256': sha256(literature) if literature.exists() else None,
            'quotas': {'comparison': selected['spec']['per_type'], 'bridge': selected['spec']['per_type']} if source == 'hotpotqa' else selected['spec']['external_type_quotas'],
            'seed': selected['spec']['sampling_seed'] + '/' + source,
            'max_passage_tokens': selected['spec']['whole_passage_max_cl100k_tokens'],
            'source_range': {'start': 21500, 'stop': 90400} if source == 'hotpotqa' else {'archive_member': 'dev.json'},
            'hotpot_page_order': 'ascending SHA256([sampling seed, page, offset]); frozen100-row pages',
            'hotpot_sampling_checkpoints': 'first fixed32-page prefix with enough eligible questions after source isolation; never inspect method outcomes; leave later raw pages unread',
            'code_sha256': {name: sha256(root / name) for name in CODE}, 'paid_api_request_cap': 0,
            'selection_reads_algorithm_scores': False, 'every_accessed_row_including_rejected_is_exposure': True,
            'label_origin': 'publisher annotations, not locally generated Gold',
            'label_is_model_pretraining_disjoint': False, 'whole_shared_corpus_across_questions': True}
    if pointer.exists() and old['spec'] != spec:
        raise ValueError('An accessed independent sampling plan cannot change its code, exposure bank, source range or selection rules')
    ident = content_hash(spec)[:24]
    folder = root / 'data/reproduction_local/confirmation_cohorts' / ident
    if (folder / 'protocol.json').exists():
        if read(folder / 'protocol.json')['spec'] != spec:
            raise ValueError('Frozen independent sampling plan changed')
    else:
        write_json(folder / 'protocol.json', {'id': ident, 'spec': spec, 'frozen_at': now()})
        for name in CODE:
            target = folder / 'source_original' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((root / name).read_bytes())
    write_json(pointer, {'id': ident, 'folder': folder.relative_to(root).as_posix()})
    return folder, spec


def prior_rows(root, spec):
    values = []
    for name, expected in spec['prior_sources'].items():
        path = Path(root) / name
        if sha256(path) != expected:
            raise ValueError('Original historical exposure bytes changed')
        value = read(path)
        values.extend(value if isinstance(value, list) else [entry['row'] for entry in value['rows']])
    return values


def validate_page(payload, metadata, dataset, offset):
    if (metadata['revision'] != dataset['revision'] or payload.get('partial')
            or payload['num_rows_total'] != dataset['total']
            or [item['row_idx'] for item in payload['rows']] != list(range(offset, offset + 100))
            or any(item.get('truncated_cells') for item in payload['rows'])):
        raise ValueError('Independent public source page is partial, truncated or from another revision')


def acquire_hotpot(folder, spec, *, max_pages=32):
    fetched, values = 0, []
    dataset = spec['dataset']
    if not (folder / 'access.json').exists():
        write_json(folder / 'access.json', {'first_access_attempt': now(), 'frozen_protocol_sha256': sha256(folder / 'protocol.json'),
                                         'source_range': spec['source_range'], 'source': 'hotpotqa', 'model_requests': 0})
    offsets = sorted(range(spec['source_range']['start'], spec['source_range']['stop'], 100),
                     key=lambda value: content_hash([spec['seed'], 'page', value]))
    for page_index, offset in enumerate(offsets):
        path = folder / 'inputs/confirmation' / (str(offset) + '.json')
        meta = path.with_suffix('.metadata.json')
        url = 'https://datasets-server.huggingface.co/rows?' + urlencode({'dataset': dataset['repository'], 'config': dataset['config'],
                                      'split': dataset['split'], 'offset': offset, 'length': 100})
        if not path.exists():
            if fetched >= max_pages:
                return values, {'state': 'acquisition_incomplete', 'new_source_pages': fetched, 'cached_rows_verified': len(values),
                                'sampling_checkpoint': False, 'unread_pages_remain': True}
            if fetched:
                time.sleep(3)
            with httpx.Client(timeout=45, follow_redirects=True) as client:
                response = client.get(url)
                response.raise_for_status()
            revision = response.headers.get('x-revision')
            if revision != dataset['revision']:
                raise ValueError('Dataset host no longer serves the pinned original revision')
            payload = response.json()
            validate_page(payload, {'revision': revision}, dataset, offset)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
            write_json(meta, {'url': url, 'revision': revision, 'sha256': sha256(path), 'retrieved_at': now()})
            fetched += 1
            print(json.dumps({'source': 'hotpotqa', 'downloaded_offset': offset, 'new_pages': fetched, 'model_requests': 0}), flush=True)
        metadata = read(meta)
        if metadata['url'] != url or metadata['sha256'] != sha256(path):
            raise ValueError('A saved independent raw page changed')
        payload = read(path)
        validate_page(payload, metadata, dataset, offset)
        values.extend(item['row'] for item in payload['rows'])
        if fetched and (page_index + 1) % 32 == 0:
            return values, {'state': 'fixed_source_block_verified', 'new_source_pages': fetched,
                            'accessed_rows': len(values), 'sampling_checkpoint': True,
                            'unread_pages_remain': page_index + 1 < len(offsets)}
    return values, {'state': 'all_raw_pages_verified', 'new_source_pages': fetched, 'accessed_rows': len(values),
                    'sampling_checkpoint': True, 'unread_pages_remain': False}


def acquire_two_wiki(folder, spec, root):
    resource = Path(root) / spec['dataset']['folder']
    for name, expected in spec['dataset']['files'].items():
        if sha256(resource / name) != expected:
            raise ValueError('The pinned official external dataset or scorer changed')
    if not (folder / 'access.json').exists():
        write_json(folder / 'access.json', {'first_access_attempt': now(), 'frozen_protocol_sha256': sha256(folder / 'protocol.json'),
                    'source': '2wikimultihopqa', 'source_member': 'dev.json', 'all_development_rows_are_exposed_after_parse': True,
                    'model_requests': 0})
    path = folder / 'raw/dev.json'
    if not path.exists():
        temporary = folder / 'raw/dev.partial'
        if temporary.exists():
            raise ValueError('A partial external source extraction exists; inspect it before continuing')
        temporary.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(resource / 'data_ids_april7.zip') as archive, archive.open('dev.json') as original, temporary.open('xb') as output:
            shutil.copyfileobj(original, output)
        temporary.rename(path)
        write_json(folder / 'raw/dev.metadata.json', {'archive_sha256': spec['dataset']['files']['data_ids_april7.zip'],
                   'member': 'dev.json', 'sha256': sha256(path)})
    metadata = read(folder / 'raw/dev.metadata.json')
    if metadata['sha256'] != sha256(path) or metadata['archive_sha256'] != spec['dataset']['files']['data_ids_april7.zip']:
        raise ValueError('Original external labelled split bytes changed')
    values = read(path)
    if not isinstance(values, list) or not values:
        raise ValueError('The original external development split is empty or malformed')
    return values, {'state': 'official_development_rows_parsed', 'accessed_rows': len(values)}


def materialize(folder, spec, values, root):
    screened, literary_excluded = values, []
    if spec.get('literature_exposure_sha256'):
        path = Path(root) / 'research/completion/related_work/exposed_examples.json'
        if sha256(path) != spec['literature_exposure_sha256']:
            raise ValueError('Examples exposed by literature reading changed after sampling was frozen')
        screened, literary_excluded = screen_literature(values, read(path))
    selected, excluded, history = select_rows(screened, prior_rows(root, spec), quotas=spec['quotas'], seed=spec['seed'],
                                             source=spec['source'], max_passage_tokens=spec['max_passage_tokens'])
    history.update(accessed_candidate_rows=len(values), literature_excluded_rows=len(literary_excluded))
    excluded = literary_excluded + excluded
    questions = [{key: row[key] for key in ('id', 'question', 'type', 'documents')} for row in selected]
    references = {row['id']: row['reference'] for row in selected}
    documents = {}
    for row in selected:
        for doc in row['documents']:
            ident = content_hash([doc['title'], doc['sentences']])[:32]
            documents[ident] = {**doc, 'id': ident, 'origin_title': doc['title']}
    for name, value in [('questions.json', questions), ('references.json', references),
                        ('documents.json', list(documents.values())), ('exclusions.json', excluded)]:
        write_json(folder / name, value)
    manifest = {'id': folder.name, 'source': spec['source'], 'candidate_id': spec['candidate_id'], 'n': len(questions),
                'types': dict(Counter(row['type'] for row in selected)), 'shared_documents': len(documents),
                'sampling_protocol_sha256': sha256(folder / 'protocol.json'), 'history': history,
                'excluded_reasons': dict(Counter(row['reason'] for row in excluded)),
                'files': {name: sha256(folder / name) for name in ('questions.json', 'references.json', 'documents.json', 'exclusions.json')},
                'label_origin': spec['label_origin'], 'shared_complete_original_contexts': True,
                'refusal_questions_in_answerable_denominator': 0, 'model_requests': 0, 'paid_api_requests': 0, 'frozen_at': now()}
    write_json(folder / 'dataset.json', manifest)
    write_json(Path(root) / 'research/completion' / ('confirmation_' + spec['source'] + '_dataset.json'), manifest)
    return manifest


def run(source, *, max_pages=32, root=ROOT):
    if not 1 <= max_pages <= 32:
        raise ValueError('Use1..32 new public source pages per resumable invocation')
    folder, spec = prepare(source, root)
    if (folder / 'dataset.json').exists():
        result = read(folder / 'dataset.json')
        if any(sha256(folder / name) != expected for name, expected in result['files'].items()):
            raise ValueError('Frozen independent questions or references changed')
        return result
    values, progress = acquire_hotpot(folder, spec, max_pages=max_pages) if source == 'hotpotqa' else acquire_two_wiki(folder, spec, root)
    write_json(folder / 'acquisition.json', {**progress, 'candidate_id': spec['candidate_id'], 'model_requests': 0, 'checked_at': now()})
    if source == 'hotpotqa' and not progress['sampling_checkpoint']:
        return progress
    try:
        return materialize(folder, spec, values, root)
    except ValueError as error:
        if source != 'hotpotqa' or not progress['unread_pages_remain'] or not str(error).startswith('Insufficient untouched source-disjoint rows;'):
            raise
        pending = {**progress, 'state': 'more_frozen_source_blocks_needed', 'selection_reason': str(error),
                   'model_requests': 0, 'checked_at': now()}
        write_json(folder / 'acquisition.json', pending)
        return pending


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=('hotpotqa', '2wikimultihopqa'))
    parser.add_argument('--max-pages', type=int, default=32)
    args = parser.parse_args()
    print(json.dumps(run(args.source, max_pages=args.max_pages), ensure_ascii=False))
