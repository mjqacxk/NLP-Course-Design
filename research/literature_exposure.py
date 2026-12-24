"""Exclude already-read paper examples without redistributing their questions."""

import argparse
import json
import re
from pathlib import Path

from research.evidence_selector import normalize
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.shared_graph_dataset import shingles

TITLE_WATCHLIST = {
    'hipporag2': ['Imperial River (Florida)', 'Amaradia (Dolj)', 'The Ancestor', 'Teafuone', 'S.O.B. (film)',
                  'Gloria (1980 film)', 'A New Life (film)', 'The Old Guard (1960 film)', 'Aulad (1968 film)',
                  'Erik Hort', 'Bernhard Lichtenberg', 'Mary, mother of Jesus', 'Reformation', 'Wittenberg (district)',
                  'Philippe I, Duke of Orléans', 'Leonora Dori'],
    'proprag': ['Mantua Cathedral', "St. Peter's Basilica", 'Vatican City', 'Camillo Serafini'],
    'catrag-published': ['Marie Curie', 'Gabriel Lippmann', 'École Normale Supérieure']}


def question_fingerprint(text):
    return {'question_sha256': content_hash(normalize(text)),
            'trigram_hashes': sorted(content_hash(list(gram)) for gram in shingles(text))}


def build(root=ROOT):
    root = Path(root)
    rows, files, titles = [], {}, set()
    patterns = [r'Question:\s*([^?]{5,450}\?)', r'\bQuery\s*\n\s*([^?]{5,450}\?)',
                r'Query\s*\(Q\):\s*([^?]{5,450}\?)', r'[“"](Which university[^?]{5,200}\?)',
                r'(What county is Erik Hort[^?]{5,150}\?)']
    for name, watchlist in TITLE_WATCHLIST.items():
        path = root / 'research/sources/related_work' / (name + '.txt')
        text = path.read_text('utf-8')
        files[path.relative_to(root).as_posix()] = sha256(path)
        found = {}
        for pattern in patterns:
            for match in re.finditer(pattern, text):
                question = ' '.join(match.group(1).split())
                if '{}' in question:
                    continue
                value = question_fingerprint(question)
                found[value['question_sha256']] = {'paper': name, **value}
        rows.extend(found.values())
        titles.update(normalize(title) for title in watchlist)
    value = {'scope': 'conservative exposure screen for examples in3 actually read papers; not benchmark questions or Gold',
             'source_files': files, 'question_fingerprints': rows, 'normalized_title_watchlist': sorted(titles),
             'question_match_threshold': .85, 'raw_questions_redistributed': False,
             'model_requests': 0, 'built_at': now(), 'code_sha256': sha256(Path(__file__))}
    write_json(root / 'research/completion/related_work/exposed_examples.json', value)
    return value


def screen(rows, bank):
    titles = set(bank.get('normalized_title_watchlist', []))
    known = {row['question_sha256'] for row in bank.get('question_fingerprints', [])}
    grams = [set(row['trigram_hashes']) for row in bank.get('question_fingerprints', [])]
    kept, rejected = [], []
    for row in rows:
        fingerprint = question_fingerprint(row['question'])
        question = set(fingerprint['trigram_hashes'])
        context = row['context']
        names = context['title'] if isinstance(context, dict) else [item[0] for item in context]
        reason = ('previous_literature_question' if fingerprint['question_sha256'] in known
                  else 'near_literature_question' if any(question | old and len(question & old) / len(question | old) >= bank.get('question_match_threshold', .85) for old in grams)
                  else 'previous_literature_example_title' if any(normalize(name) in titles for name in names) else None)
        if reason:
            rejected.append({'id': row.get('id', row.get('_id')), 'reason': reason})
        else:
            kept.append(row)
    return kept, rejected


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    result = build()
    print(json.dumps({'paper_sources': len(result['source_files']), 'exposed_question_hashes': len(result['question_fingerprints']),
                      'source_title_watchlist': len(result['normalized_title_watchlist']), 'model_requests': 0}))
