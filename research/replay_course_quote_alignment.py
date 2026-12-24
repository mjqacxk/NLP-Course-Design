"""Recompute the effect of quote alignment on frozen model responses, offline."""

import json
from collections import Counter

from backend.answer_release import verified_quotes
from backend.course_answer import parse_answer
from backend.course_parts import merge_parts
from research.course_confirmation_v2 import BASE, read_json
from research.evaluate_course_confirmation_v2 import score
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def replay():
    pointer = read_json(BASE / 'evaluation-active.json')
    folder = ROOT / pointer['folder']
    results = folder / 'results.json'
    if sha256(results) != pointer['results_sha256']:
        raise ValueError('Evaluation fingerprint differs')
    frozen_summary = read_json(results)['summary']
    cohort_file = folder.parents[1] / 'cohort.json'
    if sha256(cohort_file) != read_json(folder / 'protocol.json')['spec']['cohort']:
        raise ValueError('Evaluation cohort fingerprint differs')
    cohort = read_json(cohort_file)
    receipts = {}
    for path in (folder / 'data/release_citation_repair/requests').glob('*.json'):
        record = read_json(path)
        choices = record.get('response_json', {}).get('choices', [])
        if not choices:
            continue
        request = json.loads(record['request_json']['messages'][-1]['content'])
        receipts[request['question']] = (request['evidence'], choices[0]['message']['content'], path)

    source_results, rows = {}, []
    counts = Counter()
    for group in ('single', 'cross', 'scope_refusal'):
        for row in cohort[group]:
            before = read_json(folder / 'answers' / (row['id'] + '.json'))
            after = before
            received = receipts.get(row['question'])
            if received and 'evidence' in before:
                bound, raw, receipt = received
                evidence = before['evidence']
                if [r['text'] for r in bound] != [r['text'] for r in evidence]:
                    raise ValueError(f'Quote receipt evidence mismatch: {receipt.name}')
                try:
                    selected = verified_quotes(raw, evidence)
                    counts['repair_receipts'] += 1
                    counts['exact_accepted'] += before.get('citation_validation') == 'literal_excerpt_checked'
                    if selected:
                        formatted = {'answer': '\n'.join(f'{r["quote"]}[{r["source"]}]' for r in selected),
                                     'citations': list(dict.fromkeys(r['source'] for r in selected))}
                        answer, citations = parse_answer(json.dumps(formatted, ensure_ascii=False), evidence)
                        after = {**before, 'answer': answer, 'citations': citations, 'citation_validation': 'literal_excerpt_checked'}
                        counts['aligned_accepted'] += 1
                except (ValueError, KeyError, TypeError):
                    counts['invalid_receipts'] += 1
            if group == 'scope_refusal':
                continue
            refs = [row] if group == 'single' else row['parts']
            comparison = {'id': row['id'], 'group': group, 'exact': score(before, refs), 'aligned': score(after, refs),
                          'after': after, 'receipt': received[2].name if received else None}
            if group == 'single':
                source_results[row['id']] = after
            else:
                parts = [source_results[part['id']] for part in refs]
                split = merge_parts(parts) if all('error' not in part for part in parts) else {'error': 'Part failed'}
                comparison['split_aligned'] = score(split, refs)
                comparison['split_partwise_joint'] = all(score(result, [part])['joint']
                                                         for result, part in zip(parts, refs, strict=True))
            rows.append(comparison)

    summary = {}
    for group in ('single', 'cross'):
        selected = [row for row in rows if row['group'] == group]
        methods = ['exact', 'aligned'] + (['split_aligned'] if group == 'cross' else [])
        summary[group] = {'n': len(selected), **{m: {k: sum(row[m][k] for row in selected)
                          for k in ('all_cited', 'all_span_match', 'joint')} for m in methods}}
        for metric, value in summary[group]['exact'].items():
            if value != frozen_summary[group]['production'].get(metric, 0):
                raise ValueError(f'Frozen baseline score differs for {group}:{metric}')
    report = {'results_sha256': sha256(results), 'code_sha256': sha256(ROOT / 'backend/answer_release.py'),
              'replayed_at': now(), 'new_model_requests': 0, 'receipts': dict(counts),
              'summary': summary, 'rows': rows}
    path = folder / 'quote-alignment-replay.json'
    write_json(path, report)
    print(json.dumps({'receipts': dict(counts), 'summary': summary}, ensure_ascii=False))


if __name__ == '__main__':
    replay()
