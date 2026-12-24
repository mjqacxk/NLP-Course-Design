"""Numeric answer calibration promoted from frozen study 87c1df000f87d30bb4aa5249.

The decimal-comma adapter is the separately replayed parser fix.
This runtime module depends only on the Python standard library.
"""

import re
from fractions import Fraction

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


TARGET_QUESTION = re.compile(
    r'\b(?:how many (?:more|fewer|less)|how much (?:more|less)|difference (?:between|in)|'
    r'how many years.*between)\b|(?:相差|相隔|差多少|多多少|少多少)', re.I)


NUMBER = r'-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?'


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


def _checked_difference(question, evidence, parsed):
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


PERCENT_DECIMAL = re.compile(r'(?<![\d.,])(-?\d+),(\d{1,2})(?=\s*(?:%|percent\b))', re.I)


SCALAR_DECIMAL = re.compile(r'^\s*(-?\d+),(\d{1,2})\s*(%?)\s*$')


def normalize_percentages(text):
    return PERCENT_DECIMAL.sub(lambda match: match.group(1) + '.' + match.group(2), text)


def correct(question, evidence, parsed):
    normalized_evidence = [{**page, 'text': normalize_percentages(page['text'])} for page in evidence]
    normalized = {**parsed, 'calculation': normalize_percentages(parsed.get('calculation', ''))}
    if SCALAR_DECIMAL.fullmatch(parsed['answer']):
        normalized['answer'] = parsed['answer'].replace(',', '.')
    if normalized_evidence == evidence and normalized == parsed:
        return _checked_difference(question, evidence, parsed)
    result = _checked_difference(question, normalized_evidence, normalized)
    texts = {page['id']: page['text'] for page in evidence}
    for possibilities in result['bindings']:
        for source in possibilities:
            original = texts[source['source']]
            source['normalized_literal'] = source['literal']
            source['literal'] = original[source['start']:source['end']]
            source['normalized_unit_literal'] = source['unit_literal']
            source['unit_literal'] = original[source['end']:source['end'] + len(source['unit_literal'])]
    result['decimal_comma_normalized'] = True
    return result
