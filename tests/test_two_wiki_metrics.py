import copy
import io
import json
from contextlib import redirect_stdout

import pytest

from research.two_wiki_metrics import load_aliases, official_functions, score
from research.public_benchmark import ROOT

_TWO_WIKI_SCORER = ROOT / 'data/reproduction_local/secondary_benchmark/2wiki-resources/2wikimultihop_evaluate_v1.1.py'
_NEEDS_TWO_WIKI = pytest.mark.skipif(not _TWO_WIKI_SCORER.exists(), reason='Requires optional local 2WikiMultihopQA official scorer')


def reference():
    return {'_id': 'fixture-q', 'answer': '[FIXTURE] country name', 'answer_id': 'Qfixture',
            'supporting_facts': [['Fixture paragraph', 0]],
            'evidences': [['Fixture person', 'country', '[FIXTURE] country name']],
            'evidences_id': [['Qperson', 'country', 'Qfixture']]}


@_NEEDS_TWO_WIKI
def test_alias_answer_is_scored_by_official_functions_and_absent_triples_are_not_fake_joint():
    alias = {'Qfixture': {'aliases': ['Fixture alias'], 'demonyms': []}}
    result = score('Fixture alias', [['Fixture paragraph', 0]], reference(), alias)
    assert result['answer_em'] == result['answer_f1'] == result['support_f1'] == 1
    assert result['official_joint_f1'] is None and result['official_evidence_f1'] is None


def test_alias_jsonl_matches_official_last_record_wins_semantics():
    rows = [{'Q_id': 'Qfixture', 'aliases': ['[FIXTURE] earlier'], 'demonyms': []},
            {'Q_id': 'Qfixture', 'aliases': ['[FIXTURE] final'], 'demonyms': ['[FIXTURE] final demonym']}]
    aliases = load_aliases([json.dumps(row) for row in rows])
    assert aliases['Qfixture'] == {'aliases': ['[FIXTURE] final'], 'demonyms': ['[FIXTURE] final demonym']}


@_NEEDS_TWO_WIKI
def test_joint_requires_all_three_components_and_preserves_reference_labels():
    labels = reference()
    before = copy.deepcopy(labels)
    triples = [['Fixture person', 'country', '[FIXTURE] country name']]
    result = score(labels['answer'], labels['supporting_facts'], labels, {}, predicted_triples=triples)
    assert result['official_joint_f1'] == result['official_joint_em'] == 1
    assert score(labels['answer'], labels['supporting_facts'], labels, {}, predicted_triples=[])['official_joint_f1'] == 0
    assert labels == before


@_NEEDS_TWO_WIKI
def test_adapter_matches_unchanged_full_official_program_on_explicit_synthetic_inputs(tmp_path):
    path = ROOT / 'data/reproduction_local/secondary_benchmark/2wiki-resources/2wikimultihop_evaluate_v1.1.py'
    # Compile only its original function definitions, including eval; imports,
    # command-line entry and all actual public dataset rows remain unexecuted.
    import ast
    import itertools
    namespace = official_functions(path)
    namespace.update(json=json, itertools=itertools)
    tree = ast.parse(path.read_text('utf-8'))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'eval']
    exec(compile(tree, str(path), 'exec'), namespace)
    ref = reference()
    prediction = {'answer': {'fixture-q': 'Fixture alias'}, 'sp': {'fixture-q': [['fixture paragraph', 0]]},
                  'evidence': {'fixture-q': [['Fixture person', 'country', 'Fixture alias']]}}
    aliases = {'Qfixture': {'aliases': ['Fixture alias'], 'demonyms': []}}
    for name, value in [('gold.json', [ref]), ('pred.json', prediction)]:
        (tmp_path / name).write_text(json.dumps(value), encoding='utf-8')
    (tmp_path / 'aliases.json').write_text(json.dumps({'Q_id': 'Qfixture', **aliases['Qfixture']}) + '\n', encoding='utf-8')
    output = io.StringIO()
    with redirect_stdout(output):
        namespace['eval'](str(tmp_path / 'pred.json'), str(tmp_path / 'gold.json'), str(tmp_path / 'aliases.json'))
    official = json.loads(output.getvalue())
    actual = score('Fixture alias', prediction['sp']['fixture-q'], ref, aliases,
                   predicted_triples=prediction['evidence']['fixture-q'])
    for ours, theirs in [('answer_em', 'em'), ('answer_f1', 'f1'), ('support_f1', 'sp_f1'),
                         ('official_evidence_f1', 'evi_f1'), ('official_joint_f1', 'joint_f1')]:
        assert actual[ours] == pytest.approx(official[theirs] / 100)
