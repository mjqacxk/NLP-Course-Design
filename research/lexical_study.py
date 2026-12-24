"""Frozen, no-model document/chunk/RRF study with a separately logged external test."""

import argparse
import json
import platform
import re
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.public_benchmark import (ROOT, STOPWORDS, download, normalize_domain, now, prepared_folder,
                                       sha256, verify_download, verify_prepared, write_json)
from research.paper_protocol import content_hash

METHODS = ('doc_bm25', 'chunk_bm25', 'doc_chunk_rrf')
OUTCOMES = ('source_context_hit_at_1', 'source_context_hit_at_5', 'reciprocal_source_context_rank_at_5')


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def normalized_question(text):
    return ' '.join(text.casefold().split())


def load_queries(folder, domains):
    groups = {}
    for domain in domains:
        with (Path(folder) / f'{domain}-source-qa.jsonl').open(encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                key = (domain, normalized_question(row['question']))
                group = groups.setdefault(key, {'domain': domain, 'question': row['question'], 'gold_documents': set(), 'source_rows': 0})
                group['gold_documents'].add(row['document_id'])
                group['source_rows'] += 1
    result = []
    for key, row in sorted(groups.items()):
        row['gold_documents'] = sorted(row['gold_documents'])
        row['id'] = content_hash([key, row['gold_documents']])[:24]
        result.append(row)
    return result


def word_chunks(text, size, overlap):
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError('Invalid chunk size/overlap')
    words = list(re.finditer(r'\S+', text))
    for first in range(0, len(words), size - overlap):
        end = min(first + size, len(words))
        start_char, end_char = words[first].start(), words[end - 1].end()
        yield first, start_char, end_char, text[start_char:end_char]
        if end == len(words):
            break


def query_expression(question, limit):
    terms = list(dict.fromkeys(term for term in re.findall(r'[a-z][a-z0-9]+', question.lower()) if term not in STOPWORDS))[:limit]
    return ' OR '.join('"' + term + '"' for term in terms)


def fuse(document_ids, chunk_document_ids, k=60):
    scores = defaultdict(float)
    for ranking in (document_ids, chunk_document_ids):
        for rank, ident in enumerate(dict.fromkeys(ranking), 1):
            scores[ident] += 0.5 / (k + rank)
    return sorted(scores, key=lambda ident: (-scores[ident], ident))


def build_index(folder, source_folder, documents, chunking):
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / 'index.sqlite'
    spec = {'sources': [[doc['id'], doc['sha256']] for doc in documents], 'chunking': chunking}
    manifest_path = folder / 'index.json'
    if manifest_path.exists():
        manifest = read(manifest_path)
        if manifest['spec'] != spec or sha256(final) != manifest['sha256']:
            raise ValueError('Study index differs from its frozen input')
        return final, manifest
    started = time.perf_counter()
    chunks = 0
    with TemporaryDirectory(prefix='.index-', dir=folder) as temporary:
        staged = Path(temporary) / 'index.sqlite'
        with closing(sqlite3.connect(staged)) as db:
            db.execute("CREATE VIRTUAL TABLE docs USING fts5(document_id UNINDEXED,domain UNINDEXED,content,tokenize='porter unicode61')")
            db.execute("CREATE VIRTUAL TABLE chunks USING fts5(chunk_id UNINDEXED,document_id UNINDEXED,domain UNINDEXED,start_char UNINDEXED,end_char UNINDEXED,content,tokenize='porter unicode61')")
            for doc in documents:
                source = Path(source_folder) / doc['path']
                if sha256(source) != doc['sha256']:
                    raise ValueError('Source document changed: ' + doc['id'])
                with source.open(encoding='utf-8', newline='') as stream:
                    text = stream.read()
                db.execute('INSERT INTO docs VALUES (?,?,?)', (doc['id'], doc['domain'], text))
                rows = [(doc['id'] + ':' + str(first), doc['id'], doc['domain'], start, end, part)
                        for first, start, end, part in word_chunks(text, chunking['size'], chunking['overlap'])]
                db.executemany('INSERT INTO chunks VALUES (?,?,?,?,?,?)', rows)
                chunks += len(rows)
            db.commit()
        staged.replace(final)
    manifest = {'spec': spec, 'documents': len(documents), 'chunks': chunks, 'sha256': sha256(final),
                'build_elapsed_s': time.perf_counter() - started}
    write_json(manifest_path, manifest)
    return final, manifest


def retrieve(db, question, domain, params):
    expression = query_expression(question, params['query_terms'])
    if not expression:
        return {method: [] for method in METHODS}, []
    doc_ids = [row[0] for row in db.execute('SELECT document_id FROM docs WHERE docs MATCH ? AND domain=? ORDER BY bm25(docs),document_id LIMIT ?',
                                          (expression, domain, params['document_candidates']))]
    chunks = list(db.execute('SELECT chunk_id,document_id,start_char,end_char,bm25(chunks) FROM chunks WHERE chunks MATCH ? AND domain=? ORDER BY bm25(chunks),chunk_id LIMIT ?',
                             (expression, domain, params['chunk_candidates'])))
    chunk_docs = list(dict.fromkeys(row[1] for row in chunks))[:params['document_candidates']]
    rankings = {'doc_bm25': doc_ids, 'chunk_bm25': chunk_docs,
                'doc_chunk_rrf': fuse(doc_ids, chunk_docs, params['rrf_k'])}
    evidence = [{'chunk_id': row[0], 'document_id': row[1], 'start_char': int(row[2]), 'end_char': int(row[3]), 'bm25': row[4]} for row in chunks]
    return {method: ranking[:params['top_k']] for method, ranking in rankings.items()}, evidence


def metric(ranking, gold):
    first = next((rank for rank, ident in enumerate(ranking, 1) if ident in gold), None)
    return dict(zip(OUTCOMES, (float(first == 1), float(first is not None), 1 / first if first else 0.0)))


def summarize(rows):
    return {method: {'n': len(rows), **{key: sum(row['metrics'][method][key] for row in rows) / len(rows) if rows else None for key in OUTCOMES}}
            for method in METHODS}


def source_components(rows):
    """Shared supplied sources connect correlated questions, including multiple-source questions."""
    parent = list(range(len(rows)))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    owners = {}
    for index, row in enumerate(rows):
        for source in row['gold_documents']:
            key = (row['domain'], source)
            if key in owners:
                parent[find(index)] = find(owners[key])
            else:
                owners[key] = index
    groups = defaultdict(list)
    for index in range(len(rows)):
        groups[find(index)].append(index)
    return list(groups.values())


def paired_comparison(rows, baseline, config):
    clusters = source_components(rows)
    result = {'candidate': 'doc_chunk_rrf', 'baseline': baseline, 'paired_questions': len(rows), 'source_components': len(clusters), 'outcomes': {}}
    for outcome in OUTCOMES:
        values = np.array([row['metrics']['doc_chunk_rrf'][outcome] - row['metrics'][baseline][outcome] for row in rows])
        interval = None
        if len(clusters) >= 2:
            sums = np.array([values[group].sum() for group in clusters])
            sizes = np.array([len(group) for group in clusters])
            sampled = np.random.default_rng(config['seed']).integers(0, len(clusters), size=(config['draws'], len(clusters)))
            draws = sums[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)
            interval = [float(value) for value in np.quantile(draws, [0.025, 0.975])]
        result['outcomes'][outcome] = {'mean_difference': float(values.mean()) if len(values) else None, 'cluster_ci95': interval,
                                     'wins': int((values > 0).sum()), 'ties': int((values == 0).sum()), 'losses': int((values < 0).sum())}
    return result


def evaluate(folder, source_folder, documents, queries, config):
    path, index = build_index(folder, source_folder, documents, config['chunking'])
    query_path, raw_path = folder / 'questions.jsonl', folder / 'raw.jsonl'
    query_text = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in queries)
    if query_path.exists() and query_path.read_text('utf-8') != query_text:
        raise ValueError('Study questions changed on resume')
    query_path.write_text(query_text, 'utf-8')
    summary_path = folder / 'summary.json'
    if summary_path.exists():
        summary = read(summary_path)
        if summary['questions_sha256'] != sha256(query_path) or summary['raw_sha256'] != sha256(raw_path):
            raise ValueError('Study results changed on resume')
        return summary, [json.loads(line) for line in raw_path.read_text('utf-8').splitlines()]
    rows = []
    started = time.perf_counter()
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        for query in queries:
            rankings, evidence = retrieve(db, query['question'], query['domain'], config['retrieval'])
            rows.append({**query, 'rankings': rankings, 'metrics': {method: metric(ranking, query['gold_documents']) for method, ranking in rankings.items()},
                         'best_chunk_evidence': evidence[:20]})
    raw_path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows), 'utf-8')
    by_domain = {domain: summarize([row for row in rows if row['domain'] == domain]) for domain in sorted({row['domain'] for row in rows})}
    summary = {'n': len(rows), 'index': index, 'methods': summarize(rows), 'by_domain': by_domain,
               'retrieval_elapsed_s': time.perf_counter() - started,
               'timing_scope': 'Shared SQL rankings computed once per query for offline comparison; not per-method latency or RAG latency.',
               'comparisons': {baseline: paired_comparison(rows, baseline, config['uncertainty']) for baseline in ('doc_bm25', 'chunk_bm25')},
               'questions_sha256': sha256(query_path), 'raw_sha256': sha256(raw_path),
               'candidate_failures': [{k: row[k] for k in ('id', 'question', 'domain', 'gold_documents', 'rankings')}
                                      for row in rows if not row['metrics']['doc_chunk_rrf']['source_context_hit_at_5']][:10]}
    write_json(summary_path, summary)
    return summary, rows


def study_base(root):
    return Path(root) / 'data/public_benchmarks/lexical_study'


def protocol_spec(root):
    config = read(Path(root) / 'research/configs/lexical_study_v1.json')
    source, report = prepared_folder(root)
    if report['state'] != 'prepared':
        raise ValueError('Development corpus is not prepared')
    return {'config': config, 'development_version': report['version'], 'development_manifest_sha256': sha256(source / 'manifest.json'),
            'code': {name: sha256(Path(root) / name) for name in ('research/lexical_study.py', 'research/public_benchmark.py', 'research/paper_protocol.py')},
            'environment': {'python': platform.python_version(), 'sqlite': sqlite3.sqlite_version, 'numpy': np.__version__}}


def freeze(root=ROOT):
    spec = protocol_spec(root)
    ident = content_hash(spec)[:24]
    folder = study_base(root) / ident
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'protocol.json'
    if not path.exists():
        raw = study_base(root) / 'inputs' / spec['config']['heldout']['file']['name']
        write_json(path, {'id': ident, 'frozen_at': now(), 'spec': spec, 'holdout_raw_preexisted': raw.exists(), 'model_requests': 0})
    protocol = read(path)
    if protocol['spec'] != spec or protocol['id'] != ident:
        raise ValueError('Frozen study protocol changed')
    return folder, protocol


def check_current(root, protocol):
    if protocol_spec(root) != protocol['spec']:
        raise ValueError('Study implementation/configuration changed after freezing')


def overlap_filter(queries, development_queries, development_hashes, holdout_documents):
    known_questions = {normalized_question(row['question']) for row in development_queries}
    repeated_docs = {doc['id'] for doc in holdout_documents if doc['sha256'] in development_hashes}
    kept, excluded = [], []
    for row in queries:
        reason = 'identical_question' if normalized_question(row['question']) in known_questions else 'identical_source' if set(row['gold_documents']) & repeated_docs else None
        (excluded if reason else kept).append({**row, 'exclusion_reason': reason} if reason else row)
    return kept, excluded


def run(root=ROOT, *, allow_fetch=False):
    folder, protocol = freeze(root)
    base = study_base(root)
    with closing(sqlite3.connect(base / 'run_lock.sqlite', timeout=0)) as lock:
        lock.execute('BEGIN EXCLUSIVE')
        if (folder / 'result.json').exists():
            result = read(folder / 'result.json')
            for phase in ('development', 'heldout'):
                phase_folder = folder / phase
                summary = read(phase_folder / 'summary.json')
                if sha256(phase_folder / 'raw.jsonl') != summary['raw_sha256'] or sha256(phase_folder / 'index.sqlite') != summary['index']['sha256']:
                    raise ValueError('Saved study result/index changed')
            publish(root, folder, result, protocol, read(folder / 'selection.json'))
            return result
        source, _ = prepared_folder(root)
        manifest = verify_prepared(source)
        config = protocol['spec']['config']
        documents = [{**doc, 'domain': group['domain']} for group in manifest['domains'] for doc in group['documents'] if group['domain'] in config['development_domains']]
        dev_queries = load_queries(source, config['development_domains'])
        development, _ = evaluate(folder / 'development', source, documents, dev_queries, config)
        check_current(root, protocol)
        selection_file = folder / 'selection.json'
        selection = {'protocol_id': protocol['id'], 'candidate': config['candidate'], 'primary_comparator': config['primary_comparator'],
                     'parameters': config['retrieval'], 'development_results_sha256': sha256(folder / 'development/summary.json'),
                     'frozen_at': now(), 'reason': config['selection']}
        if selection_file.exists():
            saved = read(selection_file)
            if {k: v for k, v in saved.items() if k != 'frozen_at'} != {k: v for k, v in selection.items() if k != 'frozen_at'}:
                raise ValueError('Selection lock changed')
            selection = saved
        else:
            write_json(selection_file, selection)
        heldout = config['heldout']
        raw = base / 'inputs' / heldout['file']['name']
        if not raw.exists() and not allow_fetch:
            raise ValueError('Holdout bytes missing; use --fetch-holdout for the pinned public file')
        if allow_fetch:
            url = f"https://huggingface.co/datasets/{heldout['repository']}/resolve/{heldout['revision']}/{heldout['file']['name']}?download=true"
            download(url, raw, heldout['file'])
        verify_download(raw, heldout['file'])
        check_current(root, protocol)
        exposure_path = base / 'exposures.json'
        exposures = read(exposure_path) if exposure_path.exists() else []
        prior = [event for event in exposures if event['source_sha256'] == heldout['file']['sha256'] and event['protocol_id'] != protocol['id']]
        own = next((event for event in exposures if event['protocol_id'] == protocol['id']), None)
        if own is None:
            own = {'protocol_id': protocol['id'], 'source_sha256': heldout['file']['sha256'], 'first_question_access_at': now(),
                   'selection_sha256': sha256(selection_file), 'previous_other_studies': len(prior)}
            write_json(exposure_path, exposures + [own])
        normalized = folder / 'heldout_sources'
        normalized.mkdir(exist_ok=True)
        heldout_domain = normalize_domain(raw, heldout['domain'], normalized)
        heldout_docs = [{**doc, 'domain': heldout['domain']} for doc in heldout_domain['documents']]
        heldout_queries, exclusions = overlap_filter(load_queries(normalized, [heldout['domain']]), dev_queries,
                                                    {doc['sha256'] for doc in documents}, heldout_docs)
        write_json(folder / 'heldout_exclusions.json', exclusions)
        external, _ = evaluate(folder / 'heldout', normalized, heldout_docs, heldout_queries, config)
        primary = external['comparisons'][config['primary_comparator']]['outcomes'][config['primary_outcome']]
        fresh = not prior and not protocol['holdout_raw_preexisted']
        result = {'kind': 'offline_source_context_retrieval_study', 'state': 'complete', 'protocol_id': protocol['id'],
                  'created_at': now(), 'model_requests': 0, 'algorithm_novelty_claimed': False,
                  'protocol_frozen_at': protocol['frozen_at'], 'selection_frozen_at': selection['frozen_at'],
                  'heldout_first_access_at': own['first_question_access_at'], 'heldout_domain': heldout['domain'],
                  'fresh_external_within_logged_workflow': fresh, 'prior_other_studies': len(prior),
                  'development': development, 'heldout': external, 'heldout_source_rows': heldout_domain['source_rows'],
                  'heldout_source_documents': len(heldout_docs), 'heldout_exclusions': len(exclusions),
                  'primary_mrr_difference': primary,
                  'primary_improvement_supported': bool(fresh and primary['cluster_ci95'] and primary['cluster_ci95'][0] > 0),
                  'interpretation': config['interpretation'],
                  'raw_results_relative_folder': str(folder.relative_to(Path(root))).replace('\\', '/')}
        write_json(folder / 'result.json', result)
        publish(root, folder, result, protocol, selection)
        return result


def publish(root, folder, result, protocol, selection):
    destination = Path(root) / 'research/lexical_study'
    write_json(destination / 'runs' / protocol['id'] / 'protocol.json', protocol)
    write_json(destination / 'runs' / protocol['id'] / 'selection.json', selection)
    write_json(destination / 'status.json', result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('freeze', 'run', 'status'), nargs='?', default='status')
    parser.add_argument('--fetch-holdout', action='store_true', help='Download only the pinned public external test file after selection is frozen')
    args = parser.parse_args()
    if args.command == 'freeze':
        folder, protocol = freeze()
        print(json.dumps({'protocol_id': protocol['id'], 'frozen_at': protocol['frozen_at'], 'folder': str(folder), 'model_requests': 0}))
    elif args.command == 'run':
        result = run(allow_fetch=args.fetch_holdout)
        print(json.dumps({'protocol_id': result['protocol_id'], 'development_n': result['development']['n'], 'heldout_n': result['heldout']['n'],
                          'fresh_external': result['fresh_external_within_logged_workflow'], 'primary_mrr_difference': result['primary_mrr_difference'], 'model_requests': 0}))
    else:
        path = ROOT / 'research/lexical_study/status.json'
        print(json.dumps(read(path) if path.exists() else {'state': 'not_run', 'model_requests': 0}, ensure_ascii=False))


if __name__ == '__main__':
    main()
