"""Correct explicit difference calculations whose operands occur in source evidence."""

import re

from research.grounded_arithmetic import display, parse_number, quantities

TARGET_QUESTION = re.compile(
    r'\b(?:how many (?:more|fewer|less)|how much (?:more|less)|difference (?:between|in)|'
    r'how many years.*between)\b|(?:相差|相隔|差多少|多多少|少多少)', re.I)
NUMBER = r'-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'
DIFFERENCE = re.compile(r'(?<![\w.])(' + NUMBER + r')\s*%?(\s*[-−–]\s*)(' + NUMBER + r')\s*%?')


def correct(question, evidence, parsed, *, require_binding=True):
    original = {'answer': parsed['answer'], 'state': 'original', 'bindings': []}
    if not TARGET_QUESTION.search(question):
        return original
    source_numbers = quantities(evidence)
    candidates = []
    for match in DIFFERENCE.finditer(parsed.get('calculation', '')):
        suffix = parsed['calculation'][match.end():].lstrip()
        calculation = parsed['calculation']
        delimiter = calculation[match.end(1):match.start(3)]
        # Preserve incidental age/year ranges unless the text presents them as arithmetic.
        spaced_operator = re.search(r'\s+[-−–]\s+', delimiter)
        entire_expression = calculation.strip() == match.group().strip()
        if not suffix.startswith('=') and not spaced_operator and not entire_expression:
            continue
        values = [parse_number(match.group(index)) for index in (1, 3)]
        bound = [[row for row in source_numbers if parse_number(row['literal']) == value] for value in values]
        if require_binding and not all(bound):
            continue
        if require_binding:
            units = [{row['unit'] for row in rows if row['unit']} for rows in bound]
            if all(units) and not units[0].intersection(units[1]):
                continue
        candidates.append({'value': abs(values[0] - values[1]), 'expression': match.group().strip(),
                           'bindings': bound, 'start': match.start(), 'end': match.end()})
    if not candidates or len({row['value'] for row in candidates}) != 1:
        return original
    chosen = candidates[-1]
    return {'answer': display(chosen['value']), 'state': 'source_bound_difference' if require_binding else 'unbound_difference',
            'bindings': chosen['bindings'], 'expression': chosen['expression'],
            'calculation_span': [chosen['start'], chosen['end']]}
