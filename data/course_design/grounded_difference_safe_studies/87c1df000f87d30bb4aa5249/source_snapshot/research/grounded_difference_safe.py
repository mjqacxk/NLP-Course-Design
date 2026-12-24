"""Unit-aware single-step correction with a shared scalar-formatting baseline."""

import re

from research.grounded_arithmetic import UNIT, display, parse_number, quantities
from research.grounded_difference import NUMBER, TARGET_QUESTION

SCALES = {'hundred': 100, 'thousand': 1000, 'million': 1_000_000, 'billion': 1_000_000_000,
          '万': 10_000, '亿': 100_000_000, '万元': 10_000, '万美元': 10_000,
          '亿美元': 100_000_000, '美元': 1, '%': 1, 'percent': 1}
SCALE_TERMS = r'(?:亿美元|万美元|万元|美元|亿|万|billions?|millions?|thousands?|hundreds?|percent|%)'
SCALE_SUFFIX = re.compile(r'^\s*(' + SCALE_TERMS + r')(?![A-Za-z])', re.I)
SHARED_SCALE = re.compile(r'^\s*(?:to|and|through|[-–—])\s*' + NUMBER
                          + r'\s*(' + SCALE_TERMS + r')(?![A-Za-z])', re.I)
EXPRESSION = re.compile(r'(?<![A-Za-z0-9_.])(' + NUMBER + r')\s*(' + SCALE_TERMS
                        + r')?(\s*[-−–]\s*)(' + NUMBER + r')\s*(' + SCALE_TERMS + r')?', re.I)
QUESTION_SCALE = re.compile(
    r'\bhow (?:many|much) (?:more |fewer |less )?(billions?|millions?|thousands?)\b|'
    r'\bin (billions?|millions?|thousands?)\b|多少(亿美元|万美元|万元|万|亿)', re.I)


def scale_name(token):
    return token.lower().rstrip('s')


def source_numbers(evidence):
    texts = {page['id']: page['text'] for page in evidence}
    result = []
    for source in quantities(evidence):
        text = texts[source['source']]
        suffix = text[source['end']:]
        multiplier = SCALE_SUFFIX.match(suffix) or SHARED_SCALE.match(suffix)
        scale = SCALES[scale_name(multiplier.group(1))] if multiplier else 1
        unit = source['unit']
        if multiplier:
            token = scale_name(multiplier.group(1))
            if '美元' in token:
                unit = 'USD'
            elif token == '万元':
                unit = '元'
            elif token in {'%', 'percent'}:
                unit = 'percent'
            else:
                following_unit = UNIT.match(suffix[multiplier.end():])
                unit = following_unit.group(1).lower().rstrip('s') if following_unit else ''
        result.append({**source, 'scale': scale, 'unit': unit,
                       'canonical_value': display(parse_number(source['literal']) * scale),
                       'unit_literal': suffix[:multiplier.end()] if multiplier else ''})
    return result


def scalar_answer(answer):
    numbers = source_numbers([{'id': 'answer', 'text': answer}])
    return numbers[-1]['canonical_value'] if numbers else answer.strip()


def bind(value, explicit_scale, sources):
    matches = []
    for source in sources:
        canonical = parse_number(source['canonical_value'])
        if explicit_scale:
            match = canonical == value * SCALES[scale_name(explicit_scale)]
        else:
            match = value == canonical or value == parse_number(source['literal'])
        if match:
            matches.append(source)
    return matches


def correct(question, evidence, parsed):
    baseline = {'answer': scalar_answer(parsed['answer']), 'state': 'normalized_original', 'bindings': []}
    if not TARGET_QUESTION.search(question):
        return baseline
    sources = source_numbers(evidence)
    calculation = parsed.get('calculation', '')
    steps = []
    for match in EXPRESSION.finditer(calculation):
        suffix = calculation[match.end():].lstrip()
        delimiter = calculation[match.end(1):match.start(4)]
        if not suffix.startswith('=') and not re.search(r'\s+[-−–]\s+', delimiter) and calculation.strip() != match.group().strip():
            continue
        prefix = calculation[:match.start()].rstrip(' (')
        following = suffix.lstrip(' )]')
        if prefix[-1:] in {'+', '-', '−', '–', '*', '/', '×', '÷'} or following[:1] in {'+', '-', '−', '–', '*', '/', '×', '÷'}:
            return {**baseline, 'state': 'compound_expression'}
        left = bind(parse_number(match.group(1)), match.group(2), sources)
        right = bind(parse_number(match.group(4)), match.group(5), sources)
        # A partly ungrounded chain must not turn an intermediate result into the final answer.
        if not left or not right:
            return {**baseline, 'state': 'unbound_step'}
        differences = set()
        representations = set()
        math_left = parse_number(match.group(1)) * (SCALES[scale_name(match.group(2))] if match.group(2) else 1)
        math_right = parse_number(match.group(4)) * (SCALES[scale_name(match.group(5))] if match.group(5) else 1)
        for a in left:
            for b in right:
                if a['unit'] and b['unit'] and a['unit'] != b['unit']:
                    continue
                canonical_left = parse_number(a['canonical_value'])
                canonical_right = parse_number(b['canonical_value'])
                differences.add(abs(canonical_left - canonical_right))
                # Preserve an already consistent reporting unit, including millions/billions.
                same_reporting_unit = (not math_left or not math_right
                                       or canonical_left / math_left == canonical_right / math_right)
                if same_reporting_unit:
                    representations.add(abs(math_left - math_right))
        if len(differences) != 1:
            return {**baseline, 'state': 'ambiguous_units_or_operands'}
        steps.append({'value': differences.pop(), 'expression': match.group().strip(),
                      'representations': representations, 'bindings': [left, right],
                      'span': [match.start(), match.end()]})
    if not steps or len({row['value'] for row in steps}) != 1:
        return baseline
    question_scale = QUESTION_SCALE.search(question)
    divisor = SCALES[scale_name(next(group for group in question_scale.groups() if group))] if question_scale else 1
    step = steps[-1]
    try:
        original_value = parse_number(baseline['answer'])
    except ValueError:
        original_value = None
    if original_value in step['representations'] or original_value == step['value'] / divisor:
        return {**baseline, 'state': 'consistent_unit_representation',
                'bindings': step['bindings'], 'canonical_answer': display(step['value'])}
    return {'answer': display(step['value'] / divisor), 'state': 'source_bound_unit_aware_difference',
            'bindings': step['bindings'], 'expression': step['expression'],
            'calculation_span': step['span'], 'output_scale': divisor}
