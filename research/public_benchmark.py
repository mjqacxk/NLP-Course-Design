"""Public benchmark resources. Network is used only by the explicit fetch command; no model client."""

import argparse
import ast
import hashlib
import json
import re
import sqlite3
import subprocess
import time
from collections import defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', 'utf-8')
    temporary.replace(path)


def source_config(root=ROOT):
    return json.loads((Path(root) / 'research/configs/public_benchmark_sources.json').read_text('utf-8'))


def resource_dir(root=ROOT):
    config = source_config(root)
    return Path(root) / 'data/public_benchmarks/ultradomain' / config['revision']


def verify_download(path, spec):
    path = Path(path)
    if path.stat().st_size != spec['bytes']:
        raise ValueError('Public data size differs from the pinned source: ' + spec['name'])
    digest = sha256(path)
    if spec.get('sha256') and digest != spec['sha256']:
        raise ValueError('Public data SHA-256 differs from the pinned source: ' + spec['name'])
    if spec.get('git_blob_sha1'):
        checksum = hashlib.sha1(f"blob {spec['bytes']}\0".encode())
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                checksum.update(chunk)
        if checksum.hexdigest() != spec['git_blob_sha1']:
            raise ValueError('Public data Git blob differs from the pinned source: ' + spec['name'])
    return digest


def download(url, path, spec, *, opener=urlopen, attempts=2):
    """Resume partial downloads; publish only after size and upstream hash agree."""
    path = Path(path)
    if path.exists():
        return verify_download(path, spec)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + '.part')
    if partial.exists() and partial.stat().st_size == spec['bytes']:
        digest = verify_download(partial, spec)
        partial.replace(path)
        return digest
    for attempt in range(attempts):
        offset = partial.stat().st_size if partial.exists() else 0
        headers = {'User-Agent': 'NLP-course-benchmark-preparation/1', 'Cache-Control': 'no-cache'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        try:
            with opener(Request(url, headers=headers), timeout=60) as response:
                append = response.status == 206 and offset > 0
                if append and not response.headers.get('Content-Range', '').startswith(f'bytes {offset}-'):
                    raise ValueError('Unexpected download resume offset')
                with partial.open('ab' if append else 'wb') as stream:
                    for chunk in iter(lambda: response.read(1024 * 1024), b''):
                        stream.write(chunk)
            digest = verify_download(partial, spec)
            partial.replace(path)
            return digest
        except (OSError, ValueError):
            if attempt + 1 == attempts:
                raise
            time.sleep(1)


def fetch(root=ROOT):
    config = source_config(root)
    directory = resource_dir(root) / 'raw'
    for spec in config['files']:
        url = f"https://huggingface.co/datasets/{config['repository']}/resolve/{config['revision']}/{spec['name']}?download=true"
        digest = download(url, directory / spec['name'], spec)
        print(json.dumps({'downloaded': spec['name'], 'bytes': spec['bytes'], 'sha256': digest, 'model_requests': 0}), flush=True)


def now():
    return datetime.now(timezone.utc).isoformat()


def identity(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:24]


def normalize_domain(raw, domain, output):
    """Match official Step_0 exact-context deduplication, preserving first-seen order."""
    documents, questions = {}, []
    missing_questions = 0
    rows = 0
    for line_number, line in enumerate(Path(raw).open(encoding='utf-8'), 1):
        if not line.strip():
            continue
        rows += 1
        record = json.loads(line)
        context = record.get('context')
        if not isinstance(context, str) or not context.strip():
            raise ValueError(f'{domain}:{line_number} has no usable context')
        checksum = hashlib.sha256(context.encode()).hexdigest()
        doc_id = domain + '-doc-' + checksum[:24]
        if checksum not in documents:
            relative = f'documents/{domain}/{doc_id}.txt'
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(context.encode())
            documents[checksum] = {'id': doc_id, 'path': relative, 'sha256': checksum,
                                   'characters': len(context), 'source_context_ids': [], 'first_source_line': line_number}
        source_id = str(record.get('context_id', ''))
        if source_id and source_id not in documents[checksum]['source_context_ids']:
            documents[checksum]['source_context_ids'].append(source_id)
        question = record.get('input')
        if not isinstance(question, str) or not question.strip():
            missing_questions += 1
            continue
        questions.append({'id': domain + '-source-qa-' + str(line_number), 'domain': domain,
                          'kind': 'source_qa_not_lightrag_paper_queries', 'question': question,
                          'answers_from_source': record.get('answers'), 'document_id': doc_id,
                          'source_line': line_number, 'source_id': record.get('_id'), 'context_id': source_id})
    target = output / f'{domain}-source-qa.jsonl'
    target.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in questions), 'utf-8')
    return {'domain': domain, 'source_rows': rows, 'documents': list(documents.values()),
            'source_qa': len(questions), 'missing_questions': missing_questions,
            'characters': sum(doc['characters'] for doc in documents.values())}


def ast_template(source, variable, fields):
    """Read upstream f-string templates without importing or running upstream clients."""
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == variable for t in node.targets):
            if isinstance(node.value, ast.JoinedStr):
                result = ''
                for part in node.value.values:
                    if isinstance(part, ast.Constant) and isinstance(part.value, str):
                        result += part.value.replace('{', '{{').replace('}', '}}')
                    elif isinstance(part, ast.FormattedValue) and isinstance(part.value, ast.Name) and part.value.id in fields:
                        result += '{' + fields[part.value.id] + '}'
                    else:
                        raise ValueError('Unsupported upstream template expression')
                return result
    raise ValueError('Upstream template missing: ' + variable)


def audit_sources(root, config):
    records = []
    for source in config['official_sources']:
        folder = Path(root) / 'research/sources' / source['folder']
        commit = subprocess.check_output(['git', '-C', str(folder), 'rev-parse', 'HEAD'], text=True).strip()
        if commit != source['commit']:
            raise ValueError('Official source checkout changed: ' + source['folder'])
        names = subprocess.check_output(['git', '-C', str(folder), 'ls-tree', '-r', '--name-only', 'HEAD'], text=True).splitlines()
        questions = [name for name in names if re.search(r'(?:^|/)datasets?/questions?/|_questions\.txt$', name)]
        scripts = {name: sha256(folder / name) for name in names if name.startswith('reproduce/') and name.endswith('.py')}
        records.append({**source, 'verified_commit': commit, 'question_files_found': questions, 'script_sha256': scripts})
    current = Path(root) / 'research/sources' / config['official_sources'][0]['folder']
    generator = (current / 'reproduce/Step_2.py').read_text('utf-8')
    judge = (current / 'reproduce/batch_eval.py').read_text('utf-8')
    templates = {
        'question_generation': ast_template(generator, 'prompt', {'total_description': 'description'}),
        'pairwise_judge': ast_template(judge, 'prompt', {'query': 'query', 'answer1': 'answer1', 'answer2': 'answer2'}),
    }
    return {'sources': records, 'published_results_commit': None,
            'original_question_files': sum(len(row['question_files_found']) for row in records),
            'question_search_scope': 'Two pinned official source trees, their reproduce scripts and official reproduction documentation; not a claim that no author release exists anywhere.',
            'issues': [
                {'id': 'early_working_dir', 'scope': 'early Step_1/Step_3', 'finding': 'WORKING_DIR is a literal ../{cls}; do not execute unpatched against shared directories.'},
                {'id': 'summary_slice', 'scope': 'both Step_2 scripts', 'finding': 'End excerpt tokens[-(1000+half_tokens):1000] is empty for long documents. Preserved upstream; description policy must be fixed and declared before regenerated queries.'},
                {'id': 'answer_alignment', 'scope': 'batch_eval.py', 'finding': 'zip of independent query/answer arrays may truncate or misalign; require exact question IDs and lengths.'},
                {'id': 'judge_order', 'scope': 'batch_eval.py', 'finding': 'One answer order is emitted by default; explicit AB/BA tasks are required for the paper protocol.'},
                {'id': 'doc_schema', 'scope': 'docs/Reproduce.md', 'finding': 'Displayed JSON example omits Diversity; executable batch_eval.py includes it. Preserve all four reported dimensions.'},
            ]}, templates


def verify_prepared(folder):
    folder = Path(folder)
    manifest = json.loads((folder / 'manifest.json').read_text('utf-8'))
    for name, checksum in manifest['files'].items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or sha256(path) != checksum:
            raise ValueError('Public benchmark prepared file changed: ' + name)
    if manifest['id'] != identity(manifest['spec']):
        raise ValueError('Public benchmark preparation identity changed')
    return manifest


def prepare(root=ROOT):
    config = source_config(root)
    raw = resource_dir(root) / 'raw'
    verified = {spec['domain']: verify_download(raw / spec['name'], spec) for spec in config['files']}
    audit, templates = audit_sources(root, config)
    spec = {'schema': 'ultradomain-prepared-v1', 'revision': config['revision'], 'source_sha256': verified,
            'preparer_sha256': sha256(Path(__file__)), 'config_sha256': sha256(Path(root) / 'research/configs/public_benchmark_sources.json'),
            'upstream': audit['sources']}
    version = identity(spec)
    parent = resource_dir(root) / 'prepared'
    folder = parent / version
    if not folder.exists():
        parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.preparing-', dir=parent) as temporary:
            stage = Path(temporary) / 'corpus'
            stage.mkdir()
            domains = []
            with closing(sqlite3.connect(stage / 'lexical.sqlite')) as db:
                db.execute("CREATE VIRTUAL TABLE documents USING fts5(document_id UNINDEXED,domain UNINDEXED,content,tokenize='porter unicode61')")
                for item in config['files']:
                    row = normalize_domain(raw / item['name'], item['domain'], stage)
                    row['paper_documents'] = config['paper_documents'][item['domain']]
                    row['paper_document_count_matches'] = len(row['documents']) == row['paper_documents']
                    domains.append(row)
                    db.executemany('INSERT INTO documents VALUES (?,?,?)', [
                        (doc['id'], item['domain'], (stage / doc['path']).read_text('utf-8')) for doc in row['documents']])
                db.commit()
            write_json(stage / 'protocol_templates.json', templates)
            write_json(stage / 'source_audit.json', audit)
            files = {str(path.relative_to(stage)).replace('\\', '/'): sha256(path) for path in sorted(stage.rglob('*')) if path.is_file()}
            file_sizes = {name: (stage / name).stat().st_size for name in files}
            write_json(stage / 'manifest.json', {'id': version, 'spec': spec, 'domains': domains,
                                               'created_at': now(), 'files': files, 'file_sizes': file_sizes,
                                               'original_paper_queries': 0})
            verify_prepared(stage)
            stage.rename(folder)
    manifest = verify_prepared(folder)
    summary = {'schema': 'public-benchmark-status-v1', 'state': 'prepared', 'verified_at': now(),
               'dataset': config['repository'], 'revision': config['revision'], 'version': version,
               'manifest_relative_path': str(folder.relative_to(Path(root))).replace('\\', '/'),
               'manifest_sha256': sha256(folder / 'manifest.json'), 'model_requests': 0,
               'domains': [{**{k: v for k, v in row.items() if k != 'documents'}, 'documents': len(row['documents'])} for row in manifest['domains']],
               'original_paper_queries': 0, 'expected_paper_queries': 500, 'source_audit': audit,
               'blockers': ['Original paper queries not acquired; source QA is auxiliary data.',
                            'Published-results commit and exact model/embedding snapshots not confirmed.',
                            'Public high-level generation, baseline execution and judging require a separate budget.',
                            'Course Gold approval is separate and is not a gate for the public paper protocol.']}
    write_json(Path(root) / 'research/public_benchmark/preparation.json', summary)
    return summary


def prepared_folder(root=ROOT):
    report = json.loads((Path(root) / 'research/public_benchmark/preparation.json').read_text('utf-8'))
    folder = (Path(root) / report['manifest_relative_path']).resolve()
    if not folder.is_relative_to(resource_dir(root).resolve()):
        raise ValueError('Public benchmark path is outside its own workspace')
    if sha256(folder / 'manifest.json') != report['manifest_sha256']:
        raise ValueError('Public benchmark manifest changed')
    return folder, report


STOPWORDS = set('a an and are as at be by do does for from how in is it of on or that the their these this to was were what when where which who why with would can could should'.split())


def lexical_diagnostic(root=ROOT):
    folder, report = prepared_folder(root)
    manifest = verify_prepared(folder)
    groups = defaultdict(lambda: {'gold_documents': set(), 'source_rows': 0})
    for domain in manifest['domains']:
        for line in (folder / f"{domain['domain']}-source-qa.jsonl").read_text('utf-8').splitlines():
            row = json.loads(line)
            key = (row['domain'], ' '.join(row['question'].casefold().split()))
            groups[key]['question'] = row['question']
            groups[key]['gold_documents'].add(row['document_id'])
            groups[key]['source_rows'] += 1
    results = []
    with closing(sqlite3.connect((folder / 'lexical.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        for (domain, _), group in groups.items():
            tokens = list(dict.fromkeys(w for w in re.findall(r'[a-z][a-z0-9]+', group['question'].lower()) if w not in STOPWORDS))[:32]
            hits = db.execute('SELECT document_id,bm25(documents) FROM documents WHERE documents MATCH ? AND domain=? ORDER BY bm25(documents),document_id LIMIT 5',
                              (' OR '.join('"' + token + '"' for token in tokens), domain)).fetchall() if tokens else []
            first = next((i for i, hit in enumerate(hits, 1) if hit[0] in group['gold_documents']), None)
            results.append({'domain': domain, 'question': group['question'], 'gold_documents': sorted(group['gold_documents']),
                            'source_rows': group['source_rows'], 'hits': [{'document_id': doc, 'bm25': score} for doc, score in hits],
                            'source_context_hit_at_1': first == 1, 'source_context_hit_at_5': first is not None,
                            'reciprocal_source_context_rank_at_5': 1 / first if first else 0})
    stats = []
    for domain in manifest['domains']:
        rows = [row for row in results if row['domain'] == domain['domain']]
        stats.append({'domain': domain['domain'], 'unique_questions': len(rows), 'source_qa_rows': sum(r['source_rows'] for r in rows),
                      **{key: sum(row[key] for row in rows) / len(rows) if rows else None for key in
                         ('source_context_hit_at_1', 'source_context_hit_at_5', 'reciprocal_source_context_rank_at_5')}})
    output = resource_dir(root) / 'diagnostics' / report['version']
    output.mkdir(parents=True, exist_ok=True)
    raw = output / 'raw.jsonl'
    raw.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in results), 'utf-8')
    result = {'kind': 'auxiliary_source_qa_document_bm25_diagnostic', 'scope': 'Each domain independently; exact unique source contexts, document-level FTS5 porter BM25, top5, no model.',
              'warning': 'Source context is provided provenance, not exhaustive human relevance. Not the paper 125 high-level queries, not RAG answer accuracy or paper win rate.',
              'version': report['version'], 'checked_at': now(), 'model_requests': 0, 'domains': stats,
              'raw_relative_path': str(raw.relative_to(Path(root))).replace('\\', '/'), 'raw_sha256': sha256(raw)}
    write_json(Path(root) / 'research/public_benchmark/lexical_diagnostic.json', result)
    return result


def read_status(root=ROOT):
    try:
        folder, report = prepared_folder(root)
        manifest = json.loads((folder / 'manifest.json').read_text('utf-8'))
        for name in manifest['files']:
            path = (folder / name).resolve()
            if not path.is_relative_to(folder.resolve()) or path.stat().st_size != manifest['file_sizes'][name]:
                raise ValueError('Public benchmark derived file missing or size changed')
        return report
    except (OSError, KeyError, ValueError):
        return {'state': 'not_prepared', 'domains': [], 'original_paper_queries': 0, 'expected_paper_queries': 500}


def paper_plan(root=ROOT):
    """Lower-bound task inventory, not a paid execution authorization or cost quote."""
    from research.paper_protocol import METHODS

    resources = read_status(root)
    domains = [row['domain'] for row in resources['domains']]
    result = {'protocol': 'paper-public-ab-ba-v1', 'kind': 'read_only_public_benchmark_preparation',
              'authorized': False, 'calls_started': False, 'course_gold_required': False,
              'prepared_version': resources.get('version'), 'manifest_sha256': resources.get('manifest_sha256'),
              'dataset_revision': resources.get('revision'), 'domains': domains,
              'planned_questions': len(domains) * 125, 'questions_acquired': resources['original_paper_queries'],
              'methods': list(METHODS), 'method_runners': {method: 'not_implemented_for_public_protocol' for method in METHODS},
              'lower_bound_answer_requests': len(domains) * 125 * len(METHODS),
              'lower_bound_pairwise_judge_requests': len(domains) * 125 * 4 * 2,
              'extra_requests_not_yet_estimated': ['question generation if needed', 'entity/relation extraction and summarization',
                                                   'query rewriting/HyDE/keyword extraction', 'embedding', 'failures and retries'],
              'paper_model_targets': {'answer_and_extract': 'gpt-4o-mini', 'judge': 'gpt-4o-mini',
                                     'question_generator_in_source': 'gpt-4o', 'embedding': None, 'exact_snapshots': None},
              'paper_chunk_tokens': 1200, 'paper_gleaning': 1,
              'budget': {'id': None, 'request_cap': 0, 'token_cap': 0, 'cost_cap': 0, 'price_verified_at': None},
              'blockers': resources.get('blockers', ['Public data not prepared'])}
    result['plan_hash'] = identity(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['fetch', 'prepare', 'verify', 'diagnose', 'status', 'plan'], nargs='?', default='status')
    args = parser.parse_args()
    if args.command == 'fetch':
        fetch()
    elif args.command == 'prepare':
        print(json.dumps(prepare(), ensure_ascii=False))
    elif args.command == 'verify':
        folder, report = prepared_folder()
        config = source_config()
        for spec in config['files']:
            verify_download(resource_dir() / 'raw' / spec['name'], spec)
        manifest = verify_prepared(folder)
        print(json.dumps({'state': 'verified', 'version': report['version'], 'files': len(manifest['files']), 'model_requests': 0}))
    elif args.command == 'diagnose':
        print(json.dumps(lexical_diagnostic(), ensure_ascii=False))
    elif args.command == 'plan':
        print(json.dumps(paper_plan(), ensure_ascii=False))
    else:
        print(json.dumps(read_status(), ensure_ascii=False))


if __name__ == '__main__':
    main()
