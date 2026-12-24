"""Pinned official 2Wiki alias-aware metrics; keep its triple-based joint score."""

import ast
import copy
import itertools
import json
import re
import string
from collections import Counter
from pathlib import Path

from research.public_benchmark import ROOT, sha256

SCORER_SHA256 = '7c09ee2ec98c7ecb57df79eb68dba22eb381ab58d50e730dfcefafb4dda31458'
FUNCTIONS = {'normalize_answer', 'f1_score', 'exact_match_score', 'eval_answer', 'update_answer',
             'normalize_sp', 'update_sp', 'normalize_evi', 'update_evi'}


def official_functions(path=None):
    path = Path(path) if path else ROOT / 'data/reproduction_local/secondary_benchmark/2wiki-resources/2wikimultihop_evaluate_v1.1.py'
    if sha256(path) != SCORER_SHA256:
        raise ValueError('Pinned official2Wiki alias-aware evaluator changed')
    tree = ast.parse(path.read_text('utf-8'))
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS]
    if {node.name for node in tree.body} != FUNCTIONS:
        raise ValueError('Official2Wiki evaluator functions are missing')
    namespace = {'re': re, 'string': string, 'Counter': Counter}
    exec(compile(tree, str(path), 'exec'), namespace)
    return namespace


def aliases_for(answer_id, aliases):
    value = aliases.get(answer_id, {})
    return set(value.get('aliases', [])) | set(value.get('demonyms', []))


def score(answer, predicted_support, reference, aliases, *, predicted_triples=None, evaluator=None):
    evaluator = evaluator or official_functions()
    metrics = dict.fromkeys(('em', 'f1', 'prec', 'recall', 'sp_em', 'sp_f1', 'sp_prec', 'sp_recall',
                             'evi_em', 'evi_f1', 'evi_prec', 'evi_recall'), 0.)
    golds = {reference['answer']} | aliases_for(reference.get('answer_id', ''), aliases)
    em, precision, recall = evaluator['update_answer'](metrics, answer, golds)
    sp_em, sp_precision, sp_recall = evaluator['update_sp'](metrics, predicted_support, reference['supporting_facts'])
    result = {'answer_em': metrics['em'], 'answer_f1': metrics['f1'], 'answer_precision': metrics['prec'],
              'answer_recall': metrics['recall'], 'support_em': metrics['sp_em'], 'support_f1': metrics['sp_f1'],
              'support_precision': metrics['sp_prec'], 'support_recall': metrics['sp_recall'],
              'official_evidence_f1': None, 'official_joint_f1': None, 'official_joint_em': None,
              'official_scorer_sha256': SCORER_SHA256,
              'joint_scope': '2Wiki official joint multiplies answer, supporting-fact and reasoning-triple scores; absent triple output remains unmeasured'}
    if predicted_triples is not None:
        evidence_ids = reference.get('evidences_id', [])
        evidences = reference['evidences']
        if evidence_ids and len(evidence_ids) != len(evidences):
            raise ValueError('Original2Wiki reasoning IDs do not align with their triples')
        gold_triples = []
        for index, (subject, relation, target) in enumerate(evidences):
            subjects, targets = {subject}, {target}
            if evidence_ids:
                sub_id, rel_id, target_id = evidence_ids[index]
                if rel_id != relation:
                    raise ValueError('Original2Wiki reasoning relation ID differs from its text')
                subjects.update(aliases_for(sub_id, aliases))
                targets.update(aliases_for(target_id, aliases))
            gold_triples.append([[a, relation, b] for a, b in itertools.product(sorted(subjects), sorted(targets))])
        evi_em, evi_precision, evi_recall = evaluator['update_evi'](metrics, copy.deepcopy(predicted_triples), gold_triples)
        joint_precision, joint_recall = precision * sp_precision * evi_precision, recall * sp_recall * evi_recall
        result.update(official_evidence_f1=metrics['evi_f1'],
                      official_joint_f1=2 * joint_precision * joint_recall / (joint_precision + joint_recall) if joint_precision + joint_recall else 0.,
                      official_joint_em=float(em * sp_em * evi_em))
    return result


def load_aliases(lines):
    """Read publisher JSONL; preserve its official last-record-wins behavior."""
    aliases = {}
    for line in lines:
        row = json.loads(line)
        aliases[row['Q_id']] = {'aliases': list(row['aliases']), 'demonyms': list(row['demonyms'])}
    return aliases
