"""Audit and export the fixed course-scale evidence-packing experiment."""

import csv
import io
import json
import re
import sqlite3
import unicodedata
from collections import Counter
from importlib.metadata import version

import networkx as nx
import numpy as np
import tiktoken

from research.course_effect_study import DOMAINS, METHODS, REPORT, summary
from research.evidence_question_bank import locate, normalized
from research.four_domain_evidence_priority import SYSTEM, evidence_for, messages, score
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def cluster_interval(rows, draws=5000, seed=20261107):
    """Resample whole documents within each domain, preserving question clusters."""
    grouped = {}
    for domain, document, delta in rows:
        grouped.setdefault(domain, {}).setdefault(document, []).append(delta)
    rng = np.random.default_rng(seed)
    values = [np.array([np.mean(v) for v in documents.values()]) for documents in grouped.values()]
    samples = np.mean([rng.choice(v, size=(draws, len(v)), replace=True).mean(axis=1) for v in values], axis=0)
    return [float(v) for v in np.quantile(samples, [.025, .975])]


def independent_score(case, result):
    def canonical(value):
        value = unicodedata.normalize('NFKC', value).casefold()
        value = re.sub(r'(?<=\d)[, ](?=\d{3}(?:\D|$))', '', value)
        return ' '.join(re.findall(r'\w+', value))

    answer = ' ' + canonical(result.get('answer', '')) + ' '
    matched = result['state'] == 'completed' and all(
        any(' ' + canonical(value) + ' ' in answer for value in alternatives) for alternatives in case['required'])
    cited = set(result.get('citations', []))
    originals = {row['id']: row['data']['chunk_id'] for row in result['evidence'] if row['kind'] == 'original_chunk'}
    grounded = bool(set(case['gold_chunks']) & {chunk for ident, chunk in originals.items() if ident in cited})
    return bool(matched), bool(matched and grounded)


def audit_receipts(folder):
    with sqlite3.connect(folder / 'ledger.sqlite') as db:
        db.row_factory = sqlite3.Row
        entries = [dict(row) for row in db.execute('SELECT * FROM requests')]
    responses = {}
    counts = Counter()
    actual_input = actual_output = reserved_input = reserved_output = 0
    for row in entries:
        if row['state'] == 'reserved':
            raise ValueError('Unfinished request remains in ' + str(folder))
        path = folder / 'requests' / (row['id'] + '.json')
        assert sha256(path) == row['receipt_sha256'], path
        receipt = json.loads(path.read_text('utf8'))
        allowed = {'llm': 'http://127.0.0.1:8777/v1/chat/completions',
                   'embedding': 'http://127.0.0.1:8779/v1/embeddings'}
        assert receipt['endpoint'] == allowed[row['kind']] and receipt['paid_api'] is False
        assert content_hash([receipt['endpoint'], receipt['request_json']]) == row['id']
        counts[row['kind'] + '_' + row['state']] += 1
        reserved_input += row['input_reserve']
        reserved_output += row['output_reserve']
        if row['state'] == 'success':
            usage = receipt['response_json']['usage']
            assert usage['prompt_tokens'] == row['input_reserve']
            assert usage.get('completion_tokens', 0) == row['output_reserve']
            actual_input += usage['prompt_tokens']
            actual_output += usage.get('completion_tokens', 0)
            if row['kind'] == 'llm':
                request = receipt['request_json']
                assert request['temperature'] == 0 and request['chat_template_kwargs']['enable_thinking'] is False
                if request['messages'][0]['content'] == SYSTEM:
                    assert request['max_tokens'] == 128
                    key = content_hash(request['messages'])
                    responses[key] = (json.loads(receipt['response_json']['choices'][0]['message']['content']), receipt)
    caps = json.loads((folder / 'caps.json').read_text('utf8'))
    assert len(entries) <= caps['requests'] and reserved_input <= caps['input_tokens'] and reserved_output <= caps['output_tokens']
    return {'requests': len(entries), 'states_by_kind': dict(counts), 'actual_input_tokens': actual_input,
            'actual_output_tokens': actual_output, 'input_tokens_charged': reserved_input,
            'output_tokens_charged': reserved_output, 'paid_api_requests': 0, 'caps': caps}, responses


def verify(folder):
    from lightrag.utils_pipeline import make_custom_chunk_id

    protocol = json.loads((folder / 'protocol.json').read_text('utf8'))
    spec = protocol['spec']
    assert content_hash(spec)[:24] == folder.name
    for name, digest in spec['code_sha256'].items():
        assert sha256(ROOT / name) == digest, name
    assert sha256(ROOT / 'research/four_domain_evidence_priority.py') == spec['policy_sha256']
    selected = json.loads((folder / 'sources.json').read_text('utf8'))
    assert content_hash(selected) == spec['sources_sha256']
    frozen = json.loads((folder / 'cases.json').read_text('utf8'))
    cases = frozen['items']
    assert content_hash(cases) == frozen['sha256']
    assert len(cases) == len({normalized(c['question']).casefold() for c in cases}) == 80
    assert Counter(c['domain'] for c in cases) == dict.fromkeys(DOMAINS, 20)
    assert set(Counter(c['document_id'] for c in cases).values()) == {5}
    docs = {doc['document']['id']: doc for items in selected.values() for doc in items}
    for doc in docs.values():
        assert sha256(ROOT / doc['document']['path']) == doc['document']['sha256']
        for chunk in doc['chunks']:
            assert content_hash(chunk['content']) == chunk['content_sha256']
    old_documents = [doc for parent in (
        ROOT / 'data/reproduction_local/four_domain_mini/20347c1eb0b138128003a517',
        ROOT / 'data/reproduction_local/evidence_source_check/2977fcc784ea9772bd61518e')
        for items in json.loads((parent / 'sources.json').read_text('utf8')).values() for doc in items]
    assert not {d['document']['sha256'] for d in old_documents} & {d['document']['sha256'] for d in docs.values()}
    indices = {}
    for domain, items in selected.items():
        expected = {make_custom_chunk_id(d['document']['id'], c['content']): c['content'] for d in items for c in d['chunks']}
        graph_folder = folder / domain / 'graph' / domain
        text = json.loads((graph_folder / 'kv_store_text_chunks.json').read_text('utf8'))
        assert {key: value['content'] for key, value in text.items()} == expected
        vectors = json.loads((graph_folder / 'vdb_chunks.json').read_text('utf8'))
        assert {row['__id__'] for row in vectors['data']} == set(expected)
        assert vectors['embedding_dim'] == 1024
        graph = nx.read_graphml(graph_folder / 'graph_chunk_entity_relation.graphml')
        graph_sources = set()
        for value in [d for _, d in graph.nodes(data=True)] + [d for _, _, d in graph.edges(data=True)]:
            source_ids = set(filter(None, value.get('source_id', '').split('<SEP>')))
            assert source_ids and source_ids <= set(expected)
            graph_sources.update(source_ids)
        indices[domain] = {'documents': len(items), 'chunks': len(text), 'entities': len(graph),
                           'relations': graph.number_of_edges(), 'graph_source_chunks': len(graph_sources)}
    prep_usage, _ = audit_receipts(folder / 'preparation_inference')
    usage, actual = audit_receipts(folder / 'inference')
    encoder = tiktoken.get_encoding('cl100k_base')
    per_domain = {domain: {m: Counter() for m in METHODS} for domain in DOMAINS}
    pairs = Counter()
    document_pairs = {}
    deltas, failures, csv_rows, case_results = [], [], [], []
    matched_requests = set()
    for case in cases:
        doc = docs[case['document_id']]
        chunk = doc['chunks'][int(case['reference_source'][-1]) - 1]
        assert locate(chunk['content'], case['anchor']) == case['reference_span']
        assert normalized(case['reference']) in normalized(case['anchor'])
        expected_gold = sorted(make_custom_chunk_id(doc['document']['id'], c['content']) for c in doc['chunks']
                               if normalized(case['anchor']) in normalized(c['content']))
        assert expected_gold == case['gold_chunks'] and expected_gold
        scores = {}
        outputs = {}
        for method in METHODS:
            task = folder / case['domain'] / 'answers' / case['id']
            result = json.loads((task / (method + '.json')).read_text('utf8'))
            trace = json.loads((task / ('naive_retrieval.json' if method == 'naive' else 'hybrid_retrieval.json')).read_text('utf8'))
            assert result['evidence'] == evidence_for(trace, method)
            assert len(encoder.encode(json.dumps(result['evidence']), disallowed_special=())) <= 3000
            metrics = score(case, result)
            assert independent_score(case, result) == (metrics['answer_match'], metrics['grounded_answer'])
            per_domain[case['domain']][method].update(metrics)
            scores[method] = metrics
            record = None
            if result['state'] == 'completed':
                key = content_hash(messages(case['question'], result['evidence']))
                parsed, record = actual[key]
                assert parsed == {field: result[field] for field in ('answer', 'citations')}
                assert frozen['locked_at'] < record['started_at']
                matched_requests.add(record['id'])
            else:
                failures.append({'case': case['id'], 'method': method, 'state': result['state'], 'error': result.get('error')})
            outputs[method] = {'answer': result.get('answer'), 'citations': result.get('citations'), 'state': result['state']}
            csv_rows.append({'case_id': case['id'], 'domain': case['domain'], 'document_id': case['document_id'],
                             'method': method, 'question': case['question'], 'reference': case['reference'],
                             'answer': result.get('answer'), 'citations': json.dumps(result.get('citations', [])),
                             'state': result['state'], **metrics,
                             'input_tokens': record['response_json']['usage']['prompt_tokens'] if record else None,
                             'output_tokens': record['response_json']['usage']['completion_tokens'] if record else None,
                             'generation_elapsed_s': record['elapsed_s'] if record else None,
                             'request_id': record['id'] if record else None})
        delta = int(scores['original_first']['grounded_answer']) - int(scores['hybrid']['grounded_answer'])
        pair = 'gain' if delta > 0 else 'loss' if delta < 0 else 'same'
        pairs[pair] += 1
        document_pairs.setdefault(case['document_id'], []).append(delta)
        deltas.append((case['domain'], case['document_id'], delta))
        case_results.append({'case_id': case['id'], 'domain': case['domain'], 'document_id': case['document_id'],
                             'question': case['question'], 'reference': case['reference'], 'anchor': case['anchor'],
                             'pair': pair, 'scores': scores, 'outputs': outputs})
    totals = {m: Counter() for m in METHODS}
    for domain_values in per_domain.values():
        for method, values in domain_values.items():
            totals[method].update(values)
    calculated = summary(folder, cases)
    assert calculated['complete'] and calculated['totals'] == totals
    ci = cluster_interval(deltas)
    assert np.allclose(ci, calculated['primary_cluster_ci95'])
    primary_delta = (totals['original_first']['grounded_answer'] - totals['hybrid']['grounded_answer']) / 80
    write_json(folder / 'case_results.json', case_results)
    table = io.StringIO(newline='')
    writer = csv.DictWriter(table, fieldnames=list(csv_rows[0]))
    writer.writeheader()
    writer.writerows(csv_rows)
    (folder / 'results.csv').write_text(table.getvalue(), encoding='utf-8-sig')
    final = {'id': folder.name, 'questions': 80, 'answer_slots': 240, 'completed_answers': 240 - len(failures),
             'failed_slots': failures, 'dataset_sha256': frozen['sha256'], 'policy_sha256': spec['policy_sha256'],
             'totals': totals, 'per_domain': per_domain, 'paired_primary': pairs,
             'primary_delta': primary_delta, 'primary_cluster_ci95': ci,
             'source_document_delta': {k: float(np.mean(v)) for k, v in document_pairs.items()},
             'independent_document_clusters': 16, 'indices': indices,
             'preparation_usage': prep_usage, 'execution_usage': usage,
             'unique_answer_requests_matched': len(matched_requests),
             'answer_slots_matched_to_receipts': 240 - len(failures),
             'no_overlap_with_twenty_question_pilot_sources': True, 'locked_before_method_generation': True,
             'versions': {name: version(name) for name in ('lightrag-hku', 'numpy', 'tiktoken', 'httpx', 'networkx')},
             'local_only': True, 'human_gold': False, 'verified_at': now()}
    write_json(folder / 'verification.json', final)
    write_json(REPORT / 'results.json', final)
    return final


def export_catalog(folder):
    frozen = json.loads((folder / 'cases.json').read_text('utf8'))
    sources = json.loads((folder / 'sources.json').read_text('utf8'))
    docs = {d['document']['id']: d for values in sources.values() for d in values}
    lines = ['# 四域 80 道固定短事实主测试题', '',
             '参考答案由代理依据原文修订，属于自主标注题集。题集在三方法回答生成之前锁定。', '',
             '数据集哈希：`' + frozen['sha256'] + '`。', '']
    for index, case in enumerate(frozen['items'], 1):
        doc = docs[case['document_id']]
        chunk = doc['chunks'][int(case['reference_source'][-1]) - 1]
        lines += [f'## {index}. {case["domain"]} · {case["id"]}', '',
                  '**问题：** ' + case['question'], '', '**参考答案：** ' + case['reference'], '',
                  '**证据：** ' + case['anchor'], '',
                  '**来源：** `' + doc['document']['path'] + '`；原始块 `' + chunk['id'] + '`；块内字符区间 ' +
                  f'[{case["reference_span"]["start"]},{case["reference_span"]["end"]})。', '']
    (folder / 'question_catalog.md').write_text('\n'.join(lines), encoding='utf8')


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('export', 'verify'))
    args = parser.parse_args()
    folder = ROOT / json.loads((REPORT / 'pointer.json').read_text('utf8'))['folder']
    export_catalog(folder)
    if args.phase == 'verify':
        result = verify(folder)
        print(json.dumps({k: v for k, v in result.items() if k not in ('per_domain', 'source_document_delta')}, ensure_ascii=False))
    else:
        print(folder / 'question_catalog.md')


if __name__ == '__main__':
    main()
