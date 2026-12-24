"""Three-page real-course transfer pilot; local-only and separate from frozen studies."""

import argparse
import asyncio
import json
import sqlite3
from pathlib import Path

import networkx as nx

from backend.course_numeric import BUILD_CAPS, WORKSPACE, CourseNumericLab, lab_folder, persisted_usage, read
from backend.numeric_grounding import correct, scalar_answer
from research.local_graph_runtime import OPTIONS, make_rag
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json

PAGES = [('d88e2bac16d73c4bb430b594', 4), ('da04091fe83b6eab94525abb', 4),
         ('c2a94755bf8706ff1bc4568b', 62)]
CASES = [
    ('spam_delete', 1, 'HMM课件的垃圾邮件例子中，软模型输出的垃圾邮件概率与直接删除所用的95%阈值数值相差多少个百分点？只计算数值差，不讨论达到阈值是否足够。', '10', ['85%', '95%']),
    ('spam_folder', 1, 'HMM课件的垃圾邮件例子中，软模型的概率估计与放入垃圾箱例子的80%数值相差多少个百分点？', '5', ['85%', '80%']),
    ('thresholds', 1, 'HMM课件垃圾邮件例子中的直接删除阈值95%与放入垃圾箱例子的80%相差多少个百分点？', '15', ['95%', '80%']),
    ('hard_soft', 1, 'HMM课件垃圾邮件示例中，硬模型的100%判定与软模型的85%概率估计在数值上相差多少个百分点？这里比较示例输出而非实测准确率。', '15', ['100%', '85%']),
    ('grades', 0, '课程实施课件中，平时分占比和课程报告占比相差多少个百分点？', '0', ['50%']),
    ('bert_pairs', 2, 'Transformer课件BERT Data页中，真实下一句样本与假下一句样本的占比相差多少个百分点？', '0', ['50%']),
]


def prepare(root=ROOT):
    root = Path(root)
    old_pointer = read(root / 'research/course_design/index_pointer.json')
    old = read(root / old_pointer['folder'] / 'sources.json')
    reserved = read(root / 'data/reproduction_local/course_sources/e27bb21e219a136a3500a290/sources.json')
    excluded = {(s['document_id'], s['page_start']) for s in old}
    excluded |= {(s['document_id'], s['physical_page']) for s in reserved}
    if set(PAGES) & excluded:
        raise ValueError('Pilot must not consume old40 or reserved72 sources')
    sources = []
    with sqlite3.connect(f'file:{(root / "data/catalog.sqlite").as_posix()}?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        for ident, page in PAGES:
            row = dict(db.execute('SELECT p.*,d.name,d.path,d.sha256 FROM pages p JOIN documents d ON d.id=p.document_id WHERE p.document_id=? AND p.page=?', (ident, page)).fetchone())
            if sha256(Path(row['path'])) != row['sha256']:
                raise ValueError('Original course PDF hash differs')
            sources.append({'document_id': ident, 'page_start': page, 'page_end': page,
                'name': row['name'], 'title': row['title'], 'text': row['text'],
                'url': f'/api/documents/{ident}/file#page={page}', 'pdf_sha256': row['sha256'],
                'ocr_sha256': content_hash(row['text'])})
    questions = [{'id': name, 'question': q, 'reference': answer, 'reference_page':
                 {'document_id': sources[index]['document_id'], 'page_start': sources[index]['page_start']},
                 'required_literals': literals, 'label_type': 'agent_curated_silver',
                 'original_page_visually_checked': True} for name, index, q, answer, literals in CASES]
    spec = {'scope': 'three-real-course-pages-numeric-transfer-v1', 'sources_sha256': content_hash(sources),
            'questions_sha256': content_hash(questions), 'model': 'qwen3-4b-q4km',
            'embedding': 'bge-m3-fp16-local', 'lightRAG': '1.5.7', 'graph_options': OPTIONS,
            'reader_sha256': sha256(root / 'backend/numeric_grounding.py'),
            'generation_prompt_sha256': content_hash(__import__('backend.course_numeric', fromlist=['SYSTEM']).SYSTEM),
            'test_modes': ['naive', 'mix'], 'refusal_scored_separately': True,
            'no_confirmatory_course_claim': True, 'build_caps': BUILD_CAPS}
    ident = content_hash(spec)[:24]
    target = root / 'data/course_numeric_lab' / ident
    if not (target / 'protocol.json').is_file():
        write_json(target / 'protocol.json', {'id': ident, 'spec': spec, 'created_at': now()})
        write_json(target / 'sources.json', sources)
        write_json(target / 'questions.json', questions)
    elif read(target / 'protocol.json')['spec'] != spec:
        raise ValueError('Frozen course pilot protocol differs')
    write_json(root / 'research/course_numeric_lab/pointer.json', {'id': ident})
    return target


async def build(root=ROOT):
    target = prepare(root)
    if (target / 'ready.json').exists():
        return read(target / 'ready.json')
    client = LocalModelSession(target / 'build_inference', caps=BUILD_CAPS)
    rag = make_rag(target / 'graph', WORKSPACE, client)
    await rag.initialize_storages()
    sources = read(target / 'sources.json')
    try:
        for source in sources:
            ident = f"{source['document_id']}-p{source['page_start']}"
            # The SDK takes basename(file_path) for duplicate detection. All
            # /api/documents/<id>/file URLs would otherwise become 'file'.
            await rag.ainsert(source['text'], ids=ident, file_paths=ident + '.pdf')
        base = target / 'graph' / WORKSPACE
        chunks = read(base / 'kv_store_text_chunks.json')
        for source in sources:
            matches = [key for key, value in chunks.items() if value['content'].strip() == source['text'].strip()]
            if len(matches) != 1:
                raise ValueError('Course page must map to exactly one actual persisted graph chunk')
            source['chunk_id'] = matches[0]
        graph = nx.read_graphml(base / 'graph_chunk_entity_relation.graphml')
        vectors = read(base / 'vdb_chunks.json')
        if len(chunks) != 3 or vectors['embedding_dim'] != 1024 or len(vectors['data']) != 3 or not graph.number_of_edges():
            raise ValueError('Real graph or local embeddings not complete')
        write_json(target / 'sources.json', sources)
        result = {'pages': 3, 'chunks': len(chunks), 'entities': graph.number_of_nodes(),
                  'relations': graph.number_of_edges(), 'embedding_dimension': 1024,
                  'build_usage': client.stats(), 'completed_at': now(), 'paid_api_requests': 0}
        write_json(target / 'ready.json', result)
        return result
    finally:
        await rag.finalize_storages()


async def pilot(root=ROOT):
    target = lab_folder(root)
    lab = CourseNumericLab(root, enabled=True)
    questions = read(target / 'questions.json')
    rows = []
    try:
        for question in questions:
            for mode in ('naive', 'mix'):
                path = target / 'pilot' / f'{question["id"]}-{mode}.json'
                if path.exists():
                    result = read(path)
                else:
                    try:
                        result = await lab.query(question['question'], mode=mode)
                    except Exception as error:
                        result = {'error': f'{type(error).__name__}: {error}', 'baseline_answer': '',
                                  'calibrated_answer': '', 'citations': [], 'evidence': []}
                    write_json(path, result)
                reference = question['reference_page']
                rows.append({'question_id': question['id'], 'question': question['question'], 'mode': mode,
                    'reference': question['reference'], 'baseline_answer': result['baseline_answer'],
                    'calibrated_answer': result['calibrated_answer'],
                    'baseline_correct': scalar_answer(result['baseline_answer']) == question['reference'],
                    'calibrated_correct': scalar_answer(result['calibrated_answer']) == question['reference'],
                    'reference_page_hit': any(source['document_id'] == reference['document_id'] and source['page_start'] == reference['page_start'] for source in result['citations']),
                    'citations': result['citations'], 'calculation': result.get('calculation'),
                    'calibration': result.get('calibration'), 'retrieved_entities': len(result.get('raw_retrieval', {}).get('data', {}).get('entities', [])),
                    'retrieved_relations': len(result.get('raw_retrieval', {}).get('data', {}).get('relationships', [])),
                    'elapsed_s': result.get('elapsed_s'), 'error': result.get('error'), 'result_id': result.get('id')})
                write_json(target / 'pilot_results.json', summarize(rows, len(questions) * 2))
        # Absent quantities cannot be inferred from the model name or its pretraining.
        refusal_path = target / 'pilot/refusal.json'
        if not refusal_path.exists():
            refusal = await lab.query('这三页课件中，BERT与GPT在同一个正式测试集上的准确率相差多少个百分点？', mode='mix')
            write_json(refusal_path, refusal)
        result = summarize(rows, len(questions) * 2)
        refusal = read(refusal_path)
        result['refusal'] = {'n': 1, 'correct': refusal['calibration']['state'] == 'insufficient_course_evidence',
                             'answer': refusal['answer'], 'result_id': refusal['id']}
        result['query_usage'] = lab.client.stats() if lab.client else persisted_usage(target / 'query_inference')
        write_json(target / 'pilot_results.json', result)
        return result
    finally:
        await lab.close()


def summarize(rows, planned):
    return {'completed': len(rows), 'planned': planned, 'complete': len(rows) == planned,
            'kind': 'agent_curated_silver_course_smoke_test', 'question_count': len(CASES),
            'modes': {mode: {'n': sum(row['mode'] == mode for row in rows),
                **{metric: sum(row[metric] for row in rows if row['mode'] == mode) for metric in
                   ('baseline_correct', 'calibrated_correct', 'reference_page_hit')}} for mode in ('naive', 'mix')},
            'samples': rows, 'paid_api_requests': 0, 'updated_at': now()}


def verify(root=ROOT):
    target = lab_folder(root)
    sources = read(target / 'sources.json')
    spec = read(target / 'protocol.json')['spec']
    if content_hash([{k: v for k, v in s.items() if k != 'chunk_id'} for s in sources]) != spec['sources_sha256']:
        raise ValueError('Frozen source manifest differs')
    if content_hash(read(target / 'questions.json')) != spec['questions_sha256']:
        raise ValueError('Frozen Silver questions differ')
    base = target / 'graph' / WORKSPACE
    stored_chunks = read(base / 'kv_store_text_chunks.json')
    for source in sources:
        if source['ocr_sha256'] != content_hash(source['text']) or stored_chunks[source['chunk_id']]['content'] != source['text']:
            raise ValueError('Frozen OCR text changed')
    count = 0
    modes = {}
    for path in (target / 'queries').glob('*.json'):
        result = read(path)
        payload = {'question': result['question'], 'evidence': [
            {'id': f'C{n+1}', 'text': source['text']} for n, source in enumerate(result['evidence'])]}
        if content_hash(payload) != result['input_sha256']:
            raise ValueError('Saved retrieval evidence differs from reader input')
        texts = {f'C{n+1}': source['text'] for n, source in enumerate(result['evidence'])}
        for group in result['calibration']['bindings']:
            for binding in group:
                if texts[binding['source']][binding['start']:binding['end']] != binding['literal']:
                    raise ValueError('Numeric source offsets do not match actual retrieved source')
        for citation in result['citations']:
            if not any(citation['document_id'] == s['document_id'] and citation['page_start'] == s['page_start'] and citation['text'] == s['text'] for s in sources):
                raise ValueError('Citation differs from frozen original course page')
        raw = result['raw_retrieval'].get('data', {})
        mode = modes.setdefault(result['mode'], {'queries': 0, 'max_entities': 0, 'max_relations': 0, 'max_chunks': 0})
        mode['queries'] += 1
        for name, key in [('entities', 'entities'), ('relations', 'relationships'), ('chunks', 'chunks')]:
            mode['max_' + name] = max(mode['max_' + name], len(raw.get(key, [])))
        count += 1
    usage = []
    for stage in ('build_inference', 'query_inference'):
        folder = target / stage
        with sqlite3.connect(f'file:{(folder / "ledger.sqlite").as_posix()}?mode=ro', uri=True) as db:
            for ident, state, digest in db.execute('SELECT id,state,receipt_sha256 FROM requests'):
                receipt_path = folder / 'requests' / (ident + '.json')
                receipt = read(receipt_path)
                if sha256(receipt_path) != digest or content_hash([receipt['endpoint'], receipt['request_json']]) != ident:
                    raise ValueError('Actual local model receipt hash differs')
                if receipt['endpoint'] not in ('http://127.0.0.1:8777/v1/chat/completions', 'http://127.0.0.1:8779/v1/embeddings') or receipt['paid_api']:
                    raise ValueError('Nonlocal request in local-only pilot')
            usage.extend({'stage': stage, 'kind': kind, 'state': state, 'requests': n, 'input_tokens': inputs, 'output_tokens': outputs}
                         for kind, state, n, inputs, outputs in db.execute(
                             'SELECT kind,state,count(*),sum(input_reserve),sum(output_reserve) FROM requests GROUP BY kind,state'))
    report = {'id': target.name, 'verified_queries': count, 'source_pages': len(sources),
              'chunk_ids': [s['chunk_id'] for s in sources], 'numeric_offsets_valid': True,
              'citations_original': True, 'retrieval_modes': modes, 'model_usage': usage,
              'paid_api_requests': 0, 'checked_at': now()}
    write_json(target / 'verification.json', report)
    return report


def replay(root=ROOT):
    from backend.course_percentages import VERSION, correct as course_correct
    target = lab_folder(root)
    rows = []
    for case in read(target / 'questions.json'):
        for mode in ('naive', 'mix'):
            original = read(target / 'pilot' / f'{case["id"]}-{mode}.json')
            evidence = [{'id': f'C{n+1}', 'text': source['text']} for n, source in enumerate(original['evidence'])
                        if f'C{n+1}' in original['parsed']['citations']]
            result = course_correct(case['question'], evidence, original['parsed'])
            rows.append({'id': case['id'], 'mode': mode, 'baseline': scalar_answer(original['baseline_answer']) == case['reference'],
                         'frozen_checker': scalar_answer(original['calibrated_answer']) == case['reference'],
                         'updated_checker': result['answer'] == case['reference'], 'result': result,
                         'original_result_id': original['id']})
    value = {'kind': 'posthoc_course_adapter_replay', 'version': VERSION, 'additional_model_requests': 0,
             'modes': {mode: {'n': sum(row['mode'] == mode for row in rows),
                       **{metric: sum(row[metric] for row in rows if row['mode'] == mode)
                          for metric in ('baseline', 'frozen_checker', 'updated_checker')}} for mode in ('naive', 'mix')},
             'gains': sum(row['updated_checker'] and not row['frozen_checker'] for row in rows),
             'losses': sum(row['frozen_checker'] and not row['updated_checker'] for row in rows),
             'rows': rows, 'checked_at': now()}
    write_json(target / 'adapter_replay.json', value)
    return value


def parity(root=ROOT):
    from research.grounded_difference_locale import correct as frozen_adapter
    target = Path(root) / 'data/course_design/grounded_difference_safe_studies/87c1df000f87d30bb4aa5249'
    checked = 0
    # Only saved generations: this action never instantiates any model client.
    failed = 0
    for phase, cases in read(target / 'cohorts.json').items():
        for case in cases:
            row = read(target / 'answers' / phase / (case['id'] + '.json'))
            if not row.get('parsed'):
                failed += 1
                continue
            if correct(case['question'], case['evidence'], row['parsed']) != frozen_adapter(case['question'], case['evidence'], row['parsed']):
                raise ValueError('Runtime promotion differs from frozen adapter')
            checked += 1
    result = {'matched_successful_generations': checked, 'original_length_failures': failed,
              'additional_model_requests': 0, 'runtime_sha256': sha256(Path(root) / 'backend/numeric_grounding.py'),
              'reference_sha256': sha256(Path(root) / 'research/grounded_difference_locale.py'), 'checked_at': now()}
    write_json(Path(root) / 'research/course_numeric_lab/production_parity.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('prepare', 'build', 'pilot', 'verify', 'parity', 'replay'))
    action = parser.parse_args().action
    value = (prepare() if action == 'prepare' else verify() if action == 'verify' else parity() if action == 'parity' else replay() if action == 'replay'
             else asyncio.run(build() if action == 'build' else pilot()))
    print(json.dumps(str(value) if isinstance(value, Path) else value, ensure_ascii=False, indent=2))
