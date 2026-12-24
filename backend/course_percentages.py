"""Course-specific percentage-point representation adapter, after transfer diagnostics."""

import re

from .numeric_grounding import NUMBER, correct as validated_reader, display, normalize_percentages, parse_number, source_numbers

SINGLE_DIFFERENCE = re.compile(
    r'^\s*(' + NUMBER + r')\s*(%|percent)?\s*[-−–]\s*(' + NUMBER
    + r')\s*(%|percent)?\s*(?:=\s*' + NUMBER + r'\s*(?:%|个百分点|percent)?)?\s*$', re.I)
VERSION = 'course-percentage-point-representation-v1'


def correct(question, evidence, parsed):
    result = validated_reader(question, evidence, parsed)
    # Explicit percentage-point requests only. Compound programs and free text
    # cannot select an arbitrary intermediate subtraction.
    if '百分点' not in question or not re.search('相差|差多少|多多少|少多少', question):
        return result
    match = SINGLE_DIFFERENCE.fullmatch(normalize_percentages(parsed.get('calculation', '')))
    if not match:
        return result
    sources = [row for row in source_numbers(evidence) if row['unit'] == 'percent']
    bindings, scales = [], []
    for value, unit in ((match.group(1), match.group(2)), (match.group(3), match.group(4))):
        number = parse_number(value)
        candidates = [(number, 1)] if unit or not 0 < number <= 1 else [(number, 1), (number * 100, 100)]
        matches = [(row, scale) for canonical, scale in candidates for row in sources
                   if parse_number(row['canonical_value']) == canonical]
        # If both 0.85% and 85% occur, the representation is ambiguous.
        if not matches or len({row['canonical_value'] for row, _ in matches}) != 1:
            return result
        bindings.append([row for row, _ in matches])
        scales.append(matches[0][1])
    answer = display(abs(parse_number(bindings[0][0]['canonical_value']) - parse_number(bindings[1][0]['canonical_value'])))
    if answer == result['answer'] and scales == [1, 1]:
        return result
    return {'answer': answer, 'state': 'course_percentage_point_conversion', 'bindings': bindings,
            'operand_reporting_scales': scales, 'expression': match.group().strip(),
            'adapter_version': VERSION, 'base_state': result['state']}
