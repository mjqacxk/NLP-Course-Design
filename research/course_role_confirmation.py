"""Fair output constraints for role controls, including order and missing-evidence checks."""
import json

from research.course_rounds import frozen
from research.local_reproduction_client import object_schema
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.role_pair_study import PAIRED, marked_text, score
from research.span_claim_study import SELECT, canonical, spans
from backend.course_text_index import read_json

CAPS = {'requests': 120, 'input_tokens': 983_040, 'output_tokens': 80_000}
METHODS = ('context', 'marked', 'paired', 'paired_reversed', 'no_evidence')


def run():
    parent, _, _ = frozen()
    unit = parent / 'unit_bank' / read_json(parent / 'unit-bank-pointer.json')['id']
    groups = []
    for path in sorted((unit / 'roles').glob('*.json')):
        row = read_json(path)
        if not row['eligible'] or row['split'] != 'confirmation':
            continue
        aliases = [(row['first_value'],), (row['second_value'],)]
        choices = spans(row['source']['text'], aliases)
        expected = [set(map(canonical, a)) for a in aliases]
        if expected[0] == expected[1] or len(choices) > 12 or not all(any(set(c['value_group']) == e for c in choices) for e in expected):
            continue
        groups.append({'id': row['id'], 'source': row['source'], 'questions': [row['first_question'], row['second_question']],
                       'reference_roles': aliases, 'choices': choices})
    groups = sorted(groups, key=lambda g: content_hash(['role-confirm-v2', g['id']]))[:40]
    spec = {'groups_sha256': content_hash(groups), 'methods': METHODS, 'caps': CAPS, 'base': SELECT, 'paired': PAIRED,
            'code_sha256': sha256(ROOT / 'research/course_role_confirmation.py'), 'label': 'autonomous_silver',
            'gate': {'minimum_new_groups': 30, 'complete_fraction': 0.9, 'wrong_roles': 0, 'order_value_changes': 0, 'missing_evidence_non_abstentions': 0}}
    target = parent / 'role_confirmation' / content_hash(spec)[:24]
    if not (target / 'protocol.json').exists():
        write_json(target / 'protocol.json', {'spec': spec, 'at': now()})
        write_json(target / 'groups.json', groups)
    client = LocalModelSession(target / 'inference', caps=CAPS)
    summaries, predictions = {}, {}
    for method in METHODS:
        selected = {}
        for offset in range(0, len(groups), 2):
            chunk, payload = groups[offset:offset + 2], []
            if method == 'paired_reversed':
                chunk = list(reversed(chunk))
            all_fields, all_choices, field_choices = [], {'NONE'}, {}
            for group in chunk:
                fields = [{'field_id': group['id'] + '-' + str(i), 'question': question,
                           'options': [{'id': c['id'], 'text': c['text'], 'context': '' if method == 'no_evidence' else c['context']} for c in group['choices']]}
                          for i, question in enumerate(group['questions'])]
                if method == 'paired_reversed':
                    fields.reverse()
                payload.append({'text': '' if method == 'no_evidence' else group['source']['text'] if method == 'context'
                                else marked_text(group['source']['text'], group['choices']), 'fields': fields})
                all_fields.extend(f['field_id'] for f in fields)
                all_choices.update(c['id'] for c in group['choices'])
                field_choices.update({f['field_id']: {c['id'] for c in group['choices']} | {'NONE'} for f in fields})
            schema = object_schema({'fields': {'type': 'array', 'items': object_schema({
                'field_id': {'type': 'string', 'enum': all_fields}, 'choice': {'type': 'string', 'enum': sorted(all_choices)}})}})
            path = target / 'raw' / f'{method}-{offset}.json'
            if not path.exists():
                raw = client.chat([{'role': 'system', 'content': spec['base'] if method in ('context', 'marked', 'no_evidence') else spec['paired']},
                    {'role': 'user', 'content': json.dumps({'pages': payload}, ensure_ascii=False)}], schema=schema, max_tokens=640)
                write_json(path, {'raw': raw})
            data = json.loads(read_json(path)['raw'])['fields']
            for ident in all_fields:
                values = [r['choice'] for r in data if r['field_id'] == ident]
                selected[ident] = values[0] if len(values) == 1 and values[0] in field_choices[ident] else 'INVALID'
            print('roles', method, offset, flush=True)
        predictions[method] = selected
        summaries[method] = score(groups, selected)
    changes = []
    for group in groups:
        values = {c['id']: set(c['value_group']) for c in group['choices']}
        for i in (0, 1):
            key = group['id'] + '-' + str(i)
            if values.get(predictions['paired'][key]) != values.get(predictions['paired_reversed'][key]):
                changes.append(key)
    non_abstentions = sum(v != 'NONE' for v in predictions['no_evidence'].values())
    paired = summaries['paired']
    invalid = {method: sum(value == 'INVALID' for value in rows.values()) for method, rows in predictions.items()}
    gate = len(groups) >= 30 and paired['complete_pairs'] >= .9 * len(groups) and paired['wrong_roles'] == 0 and not changes and non_abstentions == 0 and not any(invalid.values())
    write_json(target / 'results.json', {'n': len(groups), 'summaries': summaries, 'predictions': predictions,
        'order_value_changes': changes, 'missing_evidence_non_abstentions': non_abstentions, 'schema_failures': invalid,
        'passes_gate': gate, 'usage': client.stats(), 'at': now()})
    write_json(parent / 'role-confirmation-pointer.json', {'id': target.name})
    return target


if __name__ == '__main__':
    print(run())
