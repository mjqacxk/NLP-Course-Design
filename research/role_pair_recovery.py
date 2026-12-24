"""Complete unexecuted frozen batches; retain invalid span IDs as failed fields."""

import argparse
import itertools
import json

from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.role_pair_study import OUT, LocalModelSession, canonical, marked_text, read_json


def complete(*, replay=False):
    target = OUT / read_json(OUT / 'pointer.json')['id']
    spec = read_json(target / 'protocol.json')['spec']
    groups = read_json(target / 'groups.json')
    if content_hash(spec)[:24] != target.name or content_hash(groups) != spec['dataset_sha256']:
        raise ValueError('Frozen role study differs')
    if any(sha256(ROOT / name) != checksum for name, checksum in spec['code_sha256'].items()):
        raise ValueError('Original study code changed')
    execution = {
        'runner_sha256': sha256(ROOT / 'research/role_pair_recovery.py'),
        'protocol_sha256': sha256(target / 'protocol.json'),
        'rule': 'Keep all responses and caps. Only execute absent batches. Unknown span IDs and missing/duplicate fields fail; no format retries.',
        'reason': 'The original runner stopped on a reversed-order response that returned literal values instead of span IDs.',
    }
    path = target / 'recovery-protocol.json'
    if path.exists():
        if read_json(path)['spec'] != execution:
            raise ValueError('Recovery runner changed')
    else:
        if replay:
            raise ValueError('Recovery was not frozen')
        write_json(path, {'spec': execution, 'at': now()})
    client = LocalModelSession(target / 'inference', caps=spec['caps'])
    predictions, summaries, value_maps = {}, {}, {}
    for method in spec['methods']:
        selected, issues = {}, []
        for number, offset in enumerate(range(0, len(groups), 2), 1):
            raw_path = target / 'raw' / f'{method}-{number}.json'
            chunk = groups[offset:offset + 2]
            payload, valid = [], {}
            for group in reversed(chunk) if method == 'paired_reversed' else chunk:
                choices = [{key: row[key] for key in ('id', 'text', 'context')} for row in group['choices']]
                fields = [{'field_id': group['id'] + '-' + str(i), 'question': question, 'options': choices}
                          for i, question in enumerate(group['questions'])]
                if method == 'paired_reversed':
                    fields.reverse()
                payload.append({'text': group['source']['text'] if method == 'context'
                                else marked_text(group['source']['text'], group['choices']), 'fields': fields})
                for row in fields:
                    valid[row['field_id']] = {choice['id'] for choice in choices} | {'NONE'}
            if not raw_path.exists():
                if replay:
                    raise ValueError('Missing frozen response')
                raw = client.chat([{'role': 'system', 'content': spec['base_prompt'] if method in ('context', 'marked') else spec['pair_prompt']},
                                   {'role': 'user', 'content': json.dumps({'pages': payload}, ensure_ascii=False)}],
                                  schema=spec['schema'], max_tokens=spec['max_tokens'])
                write_json(raw_path, {'raw': raw})
                print(method, number, flush=True)
            data = json.loads(read_json(raw_path)['raw'])['fields']
            for key, permitted in valid.items():
                answers = [row.get('choice') for row in data if row.get('field_id') == key]
                choice = answers[0] if len(answers) == 1 else 'INVALID'
                if choice not in permitted:
                    issues.append({'field_id': key, 'raw_choices': answers, 'kind': 'invalid_span_id'})
                    choice = 'INVALID'
                selected[key] = choice
        outcomes = []
        for group in groups:
            values = {row['id']: set(row['value_group']) for row in group['choices']}
            roles = []
            for i, reference in enumerate(group['reference_roles']):
                key = group['id'] + '-' + str(i)
                choice = selected[key]
                value_maps[(group['id'], choice)] = values.get(choice)
                roles.append('abstained' if choice == 'NONE' else 'invalid' if choice == 'INVALID'
                             else 'correct' if values[choice] == set(map(canonical, reference)) else 'wrong')
            outcomes.append({'id': group['id'], 'document_id': group['source']['document_id'],
                             'roles': roles, 'complete': roles == ['correct', 'correct']})
        predictions[method] = selected
        summaries[method] = {'complete_pairs': sum(row['complete'] for row in outcomes),
                             **{label + '_roles': sum(value == label for row in outcomes for value in row['roles'])
                                for label in ('correct', 'wrong', 'abstained', 'invalid')},
                             'issues': issues, 'outcomes': outcomes}
    changes, span_changes = [], []
    for key, first in predictions['paired'].items():
        group = key.rsplit('-', 1)[0]
        second = predictions['paired_reversed'][key]
        if first != second:
            span_changes.append(key)
        if first == 'INVALID' or second == 'INVALID' or value_maps.get((group, first)) != value_maps.get((group, second)):
            changes.append(key)
    comparisons = {}
    for baseline in ('context', 'marked'):
        clusters = {}
        for first, second in zip(summaries[baseline]['outcomes'], summaries['paired']['outcomes'], strict=True):
            clusters.setdefault(first['document_id'], []).append(int(second['complete']) - int(first['complete']))
        totals = [sum(rows) for rows in clusters.values()]
        observed = abs(sum(totals))
        flips = [abs(sum(sign * value for sign, value in zip(signs, totals, strict=True)))
                 for signs in itertools.product((-1, 1), repeat=len(totals))]
        comparisons[baseline] = {'delta_complete_pairs': sum(totals), 'pdf_clusters': len(totals),
                                 'two_sided_pdf_cluster_sign_flip_p': sum(value >= observed for value in flips) / len(flips)}
    gate = spec['gate']
    paired = summaries['paired']
    result = {'id': target.name, 'groups': len(groups), 'fields': 2 * len(groups), 'summaries': summaries,
              'selected_spans': predictions, 'order_value_changes_or_invalid': changes, 'order_span_changes': span_changes,
              'comparisons': comparisons,
              'passes_gate': paired['complete_pairs'] >= gate['complete_pairs_min']
              and paired['wrong_roles'] + paired['invalid_roles'] <= gate['wrong_roles_max']
              and len(changes) <= gate['reversed_order_value_changes_max'], 'usage': client.stats(), 'at': now()}
    write_json(target / 'completion-results.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'report'))
    args = parser.parse_args()
    result = complete(replay=args.command == 'report')
    print(json.dumps({key: value for key, value in result.items() if key != 'selected_spans'}, ensure_ascii=False))
