"""Check a numeric claim against the subject, marker, comparison and value in its cited release record."""
import re

from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version


def requested_field(question):
    clause = question.partition(', ')[2].strip()
    if clause.lower() == 'what inclusive lower bound does requires-python set for the python interpreter?':
        return ('python', '', '')
    match = re.fullmatch(r'what explicit inclusive minimum \(>=\) is specified for ([\w.-]+) in the '
                         r'(unconditional base requirements|requirements conditional only on the "([\w.-]+)" extra)\?', clause, re.I)
    if match:
        return ('dependency', canonicalize_name(match[1]), canonicalize_name(match[3]) if match[3] else '')
    return None


def supported(field, value, quote):
    number = re.fullmatch(r'(?:>=\s*)?(\d+(?:\.\d+)*)', value.strip())
    if not number:
        return False
    label, sep, declaration = quote.strip().partition(':')
    if not sep or '\n' in declaration:
        return False
    try:
        if field[0] == 'python' and label == 'Requires-Python':
            spec = SpecifierSet(declaration.strip())
        elif field[0] == 'dependency' and label == 'Requires-Dist':
            req = Requirement(declaration.strip())
            marker = f'extra == "{field[2]}"' if field[2] else ''
            if canonicalize_name(req.name) != field[1] or str(req.marker or '') != marker:
                return False
            spec = req.specifier
        else:
            return False
        floors = [s for s in spec if s.operator == '>=']
        return len(floors) == 1 and Version(floors[0].version) == Version(number[1])
    except (InvalidRequirement, InvalidSpecifier, InvalidVersion):
        return False


def check(question, items, cited_text):
    field = requested_field(question)
    if field is None or items is None:
        return items
    verified = [item for item in items if supported(field, item['value'], cited_text[item['citation']])]
    if not verified:
        return []
    versions = {Version(item['value'].strip().removeprefix('>=').strip()) for item in verified}
    return verified[:1] if len(versions) == 1 else []
