"""Offline recomputation of the matched-budget course and paper follow-ups."""

from collections import Counter
import json
import sqlite3

import tiktoken

from backend.followup_status import followup_snapshot
from research.bc_reader_study import prepare, read
from research.course_bridge_validation import CASES, canonical
from research.course_bridge_validation import CONDITIONS, normalize_quote
from research.course_bridge_rules import OPERANDS, solve
from research.four_domain_evidence_priority import score as paper_score, messages as paper_messages
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now
from backend.atomic_io import write_json
from research.verify_course_rounds import audit_ledger


def folder(name):
    base = ROOT / 'research' / name
    pointer = read(base / 'active.json')
    target = (ROOT / pointer['folder']).resolve()
    assert target.is_relative_to(base.resolve())
    assert sha256(target / 'results.json') == pointer['results_sha256']
    return target, read(target / 'results.json')


def successful_outputs(target):
    audit_ledger(target / 'inference/ledger.sqlite')
    records = [read(p) for p in (target / 'inference/requests').glob('*.json')]
    return {content_hash(r['request_json']['messages']): r['response_json']['choices'][0]['message']['content']
            for r in records if r.get('status_code') == 200 and 'error' not in r}


class ArchivedFailure(Exception):
    pass


class SavedChat:
    """Replay the exact archived HTTP body; never opens an HTTP connection."""
    def __init__(self, target):
        audit_ledger(target / 'inference/ledger.sqlite')
        with sqlite3.connect((target / 'inference/ledger.sqlite').as_uri() + '?mode=ro', uri=True) as db:
            self.states = dict(db.execute('SELECT id,state FROM requests'))
        self.records = {r['id']: r for r in (read(p) for p in (target / 'inference/requests').glob('*.json'))}

    def chat(self, messages, *, schema=None, max_tokens=1800):
        body = {'model': 'qwen3-4b-q4km', 'messages': messages, 'temperature': 0, 'seed': 20261106,
                'max_tokens': max_tokens, 'stream': False, 'chat_template_kwargs': {'enable_thinking': False}}
        if schema:
            body['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'result', 'strict': True, 'schema': schema}}
        key = content_hash(['http://127.0.0.1:8777/v1/chat/completions', body])
        assert key in self.states, 'Expected archived request is absent'
        if self.states[key] != 'success':
            raise ArchivedFailure(self.states[key])
        assert self.records[key]['request_json'] == body
        return self.records[key]['response_json']['choices'][0]['message']['content']


def verify_bridge(target, results):
    protocol = read(target / 'protocol.json')['spec']
    sources = protocol['sources']
    raw_outputs = successful_outputs(target)
    rows, expected_files = [], set()
    for ident, chain, question, expected in CASES:
        ids = ['P' + content_hash([ident, part])[:7] for part in chain]
        for condition, present in CONDITIONS.items():
            name = f'{ident}-{condition}.json'
            expected_files.add(name)
            result = read(target / 'outputs' / name)
            evidence = {ids[i]: sources[chain[i]]['text'] for i in present}
            parsed = result.get('parsed', {})
            if not result.get('error'):
                assert json.loads(result['raw']) == parsed
                from research.course_bridge_validation import PROMPT
                messages = [{'role': 'system', 'content': PROMPT}, {'role': 'user', 'content': json.dumps(
                    {'question': question, 'excerpts': evidence}, ensure_ascii=False)}]
                assert raw_outputs[content_hash(messages)] == result['raw']
            bound = {}
            for fact in parsed.get('facts', []):
                key = fact['source']
                quote = normalize_quote(evidence[key], fact['quote']) if key in evidence else None
                if quote:
                    bound[key] = quote
            raw = parsed.get('final', '').strip()
            delivered = raw if len(bound) == 2 else ''
            rows.append({'id': ident, 'condition': condition, 'error': bool(result.get('error')),
                'raw_attempt': bool(raw), 'raw_correct': canonical(raw) == canonical(expected),
                'delivered_correct': canonical(delivered) == canonical(expected), 'delivered': delivered,
                'all_present_sources_retained': bool(present) and set(evidence) <= set(bound), 'bound_quotes': bound})
    assert {p.name for p in (target / 'outputs').glob('*.json')} == expected_files
    summary = {name: dict(+Counter({key: sum(r[key] for r in rows if r['condition'] == name) for key in (
        'error', 'raw_attempt', 'raw_correct', 'delivered_correct', 'all_present_sources_retained')}, n=len(CASES)))
        for name in CONDITIONS}
    assert results['complete'] and results['rows'] == rows and results['summary'] == summary
    replay = read(target / 'rule-replay.json')
    assert replay['code_sha256'] == sha256(ROOT / 'research/course_bridge_rules.py')
    expected_rows = []
    for ident, chain, question, expected in CASES:
        for condition, present in CONDITIONS.items():
            value = solve(chain, OPERANDS[ident], sources, {chain[i]: sources[chain[i]] for i in present})
            expected_rows.append({'id': ident, 'condition': condition, 'question': question,
                'operands': OPERANDS[ident], 'correct': canonical(value['final']) == canonical(expected), **value})
    expected_summary = {name: dict(Counter('correct' if r['correct'] else 'withheld' if not r['final'] else 'wrong'
        for r in expected_rows if r['condition'] == name)) for name in CONDITIONS}
    assert replay['rows'] == expected_rows and replay['summary'] == expected_summary


def verify_paper(target, results):
    inputs = read(target / 'inputs.json')
    raw_outputs = successful_outputs(target)
    rows, expected_files = [], set()
    methods = ('text_supplement', 'graph_supplement')
    for item in inputs:
        case = item['case']
        for method in methods:
            name = f'{case["id"]}-{method}.json'
            expected_files.add(name)
            result = read(target / 'answers' / name)
            evidence = item['contexts'][method]
            assert result['evidence'] == evidence
            if not result.get('error'):
                raw = json.loads(raw_outputs[content_hash(paper_messages(case['question'], evidence))])
                assert result['answer'] == raw['answer'] and result['citations'] == raw['citations']
            anchor = ' '.join(case['anchor'].split())
            visible = [r['data']['chunk_id'] for r in evidence if r['kind'] == 'original_chunk'
                       and anchor in ' '.join(r['data']['content'].split())]
            rows.append({'id': case['id'], 'domain': case['domain'], 'method': method,
                         'error': bool(result.get('error')), **paper_score({**case, 'gold_chunks': visible}, result)})
    assert {p.name for p in (target / 'answers').glob('*.json')} == expected_files
    summary = {method: {key: sum(r[key] for r in rows if r['method'] == method) for key in
                       ('answer_match', 'grounded_answer', 'gold_in_context', 'error')} for method in methods}
    groups = {(r['id'], r['method']): r['grounded_answer'] for r in rows}
    paired = Counter(int(groups[i['case']['id'], methods[1]]) - int(groups[i['case']['id'], methods[0]]) for i in inputs)
    assert results['summary'] == summary
    assert results['graph_relative_to_text'] == {'wins': paired[1], 'ties': paired[0], 'losses': paired[-1]}
    assert results['domains'] == dict(Counter(i['case']['domain'] for i in inputs))
    assert sorted(results['scores'], key=lambda r: (r['id'], r['method'])) == sorted(rows, key=lambda r: (r['id'], r['method']))


def verify():
    _, _, cases, _, queries = prepare()
    fair, fair_results = folder('course_reader_fair')
    lines, line_results = folder('course_line_reader')
    bridge, bridge_results = folder('course_bridge_validation')
    paper, paper_results = folder('paper_equal_supplement')
    protocol = read(fair / 'protocol.json')['spec']
    assert sha256(ROOT / 'research/course_reader_fair.py') == protocol['code_sha256']
    encoder = tiktoken.get_encoding('cl100k_base')
    from research import course_reader_fair as fair_reader, course_line_reader as line_reader
    fair_chat, line_chat = SavedChat(fair), SavedChat(lines)
    totals = {m: Counter() for m in ('whole', 'facet_same_pages', 'facet_split_pages')}
    line_counts = Counter(n=27, errors=0)
    for case in cases:
        ident = case['id']
        required = {(s['document_id'], s['page_start']) for s in case['sources'].values()}
        outputs = {m: read(fair / 'answers' / f'{ident}-{m}.json') for m in totals}
        assert outputs['whole']['evidence'] == outputs['facet_same_pages']['evidence']
        for method, result in outputs.items():
            evidence = result['evidence']
            try:
                if method == 'whole':
                    replayed = fair_reader.response(fair_chat, case['question'], evidence, protocol['answer_token_cap'])
                    selected = {tuple(r) for r in replayed['citations']}
                    replayed['citations'] = [r for r in evidence if (r['document_id'], r['page_start']) in selected]
                else:
                    replayed = fair_reader.facet_answer(fair_chat, case['question'], evidence,
                        queries[ident] if method == 'facet_split_pages' else None)
            except ArchivedFailure:
                assert result.get('error')
            else:
                assert not result.get('error')
                assert all(result[key] == value for key, value in replayed.items())
            assert len(evidence) <= protocol['page_cap']
            n = len(encoder.encode('\n\n'.join(r['text'] for r in evidence), disallowed_special=()))
            assert n <= protocol['text_token_cap'] and n == result['budget']['context_tokens']
            def keys(rows):
                return {(r['document_id'], r['page_start']) for r in rows}
            totals[method].update(n=1, tokens=n, all_packed=required <= keys(evidence),
                                  all_cited=required <= keys(result['citations']), error=bool(result.get('error')),
                                  withheld_parts=sum(r['state'] == 'withheld' for r in result.get('parts', [])))
        result = read(lines / 'answers' / f'{ident}.json')
        assert result['evidence'] == outputs['facet_split_pages']['evidence']
        replayed = line_reader.answer(line_chat, case['question'], queries[ident], result['evidence'])
        assert all(result[key] == value for key, value in replayed.items())
        for part in result.get('bindings', {}).values():
            if part:
                text = result['evidence'][int(part['source'][1:]) - 1]['text']
                quote = '\n'.join(text.splitlines()[part['start'] - 1:part['end']]).strip()
                assert part['quote'] == quote
        line_counts['bound_parts'] += sum(part is not None for part in result.get('bindings', {}).values())
        line_counts['approved_parts'] += sum(v['supported'] for v in result.get('decisions', {}).values())
        line_counts['errors'] += bool(result.get('error'))
        for method in ('line_only', 'line_checked'):
            cited = {(r['document_id'], r['page_start']) for r in result.get(method, {}).get('citations', [])}
            line_counts[method + '_all_cited'] += required <= cited
    assert all(dict(+value) == fair_results['summary'][method] for method, value in totals.items())
    assert dict(line_counts) == line_results['summary']
    assert fair_results['complete'] and line_results['complete']
    assert {p.name for p in (fair / 'answers').glob('*.json')} == {f'{c["id"]}-{m}.json' for c in cases for m in totals}
    assert {p.name for p in (lines / 'answers').glob('*.json')} == {c['id'] + '.json' for c in cases}
    reviews = read(lines / 'assistant-semantic-review.json')
    assert len(reviews['rows']) == 27
    assert dict(Counter(r['verdict'] for r in reviews['rows'])) == reviews['counts']
    for row in reviews['rows']:
        assert sha256(lines / 'answers' / (row['id'] + '.json')) == row['answer_sha256']
    rules = read(bridge / 'rule-replay.json')
    verify_bridge(bridge, bridge_results)
    assert rules['model_results_sha256'] == sha256(bridge / 'results.json')
    assert rules['summary'] == {'both': {'correct': 6}, 'only_first': {'withheld': 6},
                                'only_second': {'withheld': 6}, 'none': {'withheld': 6}}
    expected = {c[0]: c[3] for c in CASES}
    for row in rules['rows']:
        if row['condition'] == 'both':
            assert canonical(row['final']) == canonical(expected[row['id']])
        else:
            assert row['final'] == ''
    inputs = read(paper / 'inputs.json')
    verify_paper(paper, paper_results)
    paper_protocol = read(paper / 'protocol.json')['spec']
    assert content_hash(inputs) == paper_protocol['input_sha256']
    token_paths = list((paper / 'inference/requests').glob('*.json'))
    assert len(token_paths) == 30 and paper_results['n'] == len(inputs) == 15
    for item in inputs:
        left, right = item['contexts']['text_supplement'], item['contexts']['graph_supplement']
        assert left[0] == right[0]
        assert left[1]['kind'] == 'original_chunk' and right[1]['kind'] == 'generated_graph_description'
    requests = {name: audit_ledger(target / 'inference/ledger.sqlite')['usage'] for name, target in (
        ('fair', fair), ('line', lines), ('bridge', bridge), ('paper', paper))}
    for name, target in [('line', lines), ('bridge', bridge), ('paper', paper)]:
        spec = read(target / 'protocol.json')['spec']
        code = {'line': 'research/course_line_reader.py', 'bridge': 'research/course_bridge_validation.py',
                'paper': 'research/paper_equal_supplement.py'}[name]
        assert sha256(ROOT / code) == spec['code_sha256']
    result_hashes = {name: sha256(target / 'results.json') for name, target in (
        ('course_reader_fair', fair), ('course_line_reader', lines),
        ('course_bridge_validation', bridge), ('paper_equal_supplement', paper))}
    output = {'at': now(), 'passed': True, 'fair_outputs': 81, 'line_outputs': 27,
              'bridge_outputs': 24, 'paper_outputs': 30, 'assistant_reviews': 27,
              'ledgers': requests, 'new_model_requests': 0, 'semantic_review_is_human_gold': False,
              'result_hashes': result_hashes, 'rule_replay_sha256': sha256(bridge / 'rule-replay.json'),
              'verifier_sha256': sha256(ROOT / 'research/verify_course_followup.py'),
              'checks': ['fair_http_body_and_answer_replay', 'line_http_body_and_answer_replay',
                         'fair_counts', 'line_counts', 'bridge_raw_answers_and_counts', 'rule_execution',
                         'paper_answers_and_scores_and_pairs', 'exact_output_id_sets', 'receipt_hashes_and_budgets']}
    assert len(followup_snapshot(ROOT)) == 4
    ident = content_hash({k: v for k, v in output.items() if k != 'at'})[:24]
    path = ROOT / 'research/followup_checks' / ident / 'verification.json'
    write_json(path, output)
    write_json(ROOT / 'research/followup-release.json', {'path': path.relative_to(ROOT).as_posix(), 'sha256': sha256(path)})
    print(output)
    return output


if __name__ == '__main__':
    verify()
