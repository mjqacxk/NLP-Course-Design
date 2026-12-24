"""Bind arithmetic operands to original numeric spans and execute bounded operations."""

import re
from fractions import Fraction
from functools import reduce
from operator import mul

SMALL = dict(zip(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(),
    range(20), strict=True))
TENS = dict(zip('twenty thirty forty fifty sixty seventy eighty ninety'.split(), range(20, 100, 10), strict=True))
WORD_NUMBER = r'\b(?:' + '|'.join(TENS) + r')(?:[- ](?:' + '|'.join(list(SMALL)[1:10]) + r'))?\b'
WORD_NUMBER += r'|\b(?:' + '|'.join(SMALL) + r')\b'
PATTERN = re.compile(
    r'(?<![A-Za-z0-9_.])-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![A-Za-z0-9_])|'
    + WORD_NUMBER, re.I)
UNIT = re.compile(r'^\s*-?\s*(yards?|points?|years?|percent|%|万美元|万元|美元|亿|万)(?![A-Za-z])', re.I)
OPERATIONS = ('select', 'sum', 'subtract', 'absolute_difference', 'multiply', 'divide',
              'average', 'minimum', 'maximum', 'count', 'percent_complement', 'abstain')


def parse_number(text):
    word = text.lower()
    if word in SMALL:
        return Fraction(SMALL[word])
    parts = word.replace('-', ' ').split()
    if parts and parts[0] in TENS:
        return Fraction(TENS[parts[0]] + (SMALL[parts[1]] if len(parts) == 2 else 0))
    return Fraction(text.replace(',', ''))


def display(value):
    if value.denominator == 1:
        return str(value.numerator)
    return format(float(value), '.10g')


def quantities(evidence):
    result = []
    for page in evidence:
        for match in PATTERN.finditer(page['text']):
            value = parse_number(match.group())
            unit = UNIT.match(page['text'][match.end():])
            result.append({
                'id': f'N{len(result) + 1}', 'source': page['id'], 'start': match.start(), 'end': match.end(),
                'literal': match.group(), 'value': display(value),
                'unit': unit.group(1).lower().rstrip('s').replace('%', 'percent') if unit else '',
                'context': page['text'][max(0, match.start() - 65):match.end() + 85],
            })
    return result


def execute(plan, evidence):
    """No generated Python, free constants, or ungrounded numeric operands."""
    index = {row['id']: row for row in quantities(evidence)}
    operation = plan['operation']
    ids = plan['operands']
    if operation not in OPERATIONS or operation == 'abstain':
        return {'answer': '', 'citations': [], 'state': 'abstained'}
    if not 1 <= len(ids) <= 8 or any(ident not in index for ident in ids):
        return {'answer': '', 'citations': [], 'state': 'invalid_operand'}
    if operation in {'subtract', 'absolute_difference', 'divide'} and len(ids) != 2:
        return {'answer': '', 'citations': [], 'state': 'invalid_arity'}
    if operation == 'select' and len(ids) != 1:
        return {'answer': '', 'citations': [], 'state': 'invalid_arity'}
    if operation == 'count' and len(ids) != len(set(ids)):
        return {'answer': '', 'citations': [], 'state': 'duplicate_count'}
    selected = [index[ident] for ident in ids]
    units = {row['unit'] for row in selected if row['unit']}
    if operation in {'sum', 'subtract', 'absolute_difference', 'average', 'minimum', 'maximum'} and len(units) > 1:
        return {'answer': '', 'citations': [], 'state': 'incompatible_units'}
    values = [parse_number(row['literal']) for row in selected]
    if operation == 'divide' and not values[1]:
        return {'answer': '', 'citations': [], 'state': 'division_by_zero'}
    calculations = {
        'select': lambda: values[0], 'sum': lambda: sum(values, Fraction()),
        'subtract': lambda: values[0] - values[1],
        'absolute_difference': lambda: abs(values[0] - values[1]),
        'multiply': lambda: reduce(mul, values, Fraction(1)),
        'divide': lambda: values[0] / values[1], 'average': lambda: sum(values) / len(values),
        'minimum': lambda: min(values), 'maximum': lambda: max(values),
        'count': lambda: Fraction(len(values)), 'percent_complement': lambda: 100 - sum(values),
    }
    return {'answer': display(calculations[operation]()),
            'citations': sorted({row['source'] for row in selected}),
            'operands': selected, 'state': 'executed'}
