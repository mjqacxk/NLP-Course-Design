"""Post-hoc PEP 440 parser check on the frozen holdout outputs; never overwrite their original scores."""
from packaging.requirements import InvalidRequirement, Requirement
from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from research.evaluate_revision import judge
from research.revision_citation_check import requested_field
from research.revision_guard_study import freeze
from research.revision_sources import OUT, WORK, read, write_json


def validated(question, items, quotes):
    field = requested_field(question)
    if items is None or field is None:
        return items
    values = {}
    for item in items:
        name, _, text = quotes[item['citation']].strip().partition(':')
        try:
            value = Version(item['value'].strip().removeprefix('>=').strip())
            if name == 'Requires-Python' and field[0] == 'python':
                spec = SpecifierSet(text.strip())
            elif name == 'Requires-Dist' and field[0] == 'dependency':
                req = Requirement(text.strip())
                marker = f'extra == "{field[2]}"' if field[2] else ''
                if canonicalize_name(req.name) != field[1] or str(req.marker or '') != marker:
                    continue
                spec = req.specifier
            else:
                continue
            floors = [s for s in spec if s.operator == '>=']
            if len(floors) == 1 and Version(floors[0].version) == value:
                values.setdefault(value, item)
        except (InvalidVersion, InvalidSpecifier, InvalidRequirement):
            continue
    return list(values.values()) if len(values) == 1 else []


def run():
    state, bank = freeze()
    questions = {q['id']: q for q in bank}
    quotes = {d['id']:d['quote'] for docs in state.values() for d in docs}
    groups = {}
    changed = []
    for row in read(WORK/'guard_heldout_cases.json'):
        q = questions[row['id']]
        result = validated(q['question'],row['original'],quotes)
        score = judge(dict(new=q['new'],old=q['old'],response=result))['strict']
        if result != row['after']:
            changed.append(dict(id=q['id'],before=row['after'],after=result))
        group = groups.setdefault(q['kind'],dict(n=0,strict=0))
        group['n'] += 1
        group['strict'] += int(score)
    write_json(OUT/'guard_parser_replay.json',dict(groups=groups,changed=changed,
               design='Post-hoc parser repair using packaging.version.Version. Reused the same 26 outputs.'))


if __name__=='__main__':
    run()
