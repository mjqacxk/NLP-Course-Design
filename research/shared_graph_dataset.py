"""Prospective, source-disjoint validation data for a shared-graph study.

Only the validation cohort may be downloaded here. The final test needs a
separate, later frozen algorithm protocol; public row downloads are not model
calls. Every accessed row, including rejected rows, remains an exposure.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from research.autonomous_dataset import fetch
from research.evidence_selection_study import normalized
from research.evidence_selector import normalize
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reader_confirmation import known_files
from research.reproduction_io import now, write_json


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def shingles(text):
    words = normalize(text).split()
    width = min(3, len(words))
    return {tuple(words[i:i + width]) for i in range(len(words) - width + 1)} if width else set()


class NearQuestions:
    def __init__(self):
        self.rows = []
        self.postings = defaultdict(set)

    def add(self, text):
        grams = shingles(text)
        index = len(self.rows)
        self.rows.append(grams)
        for gram in grams:
            self.postings[gram].add(index)

    def matches(self, text):
        grams = shingles(text)
        candidates = set().union(*(self.postings.get(gram, set()) for gram in grams)) if grams else set()
        return any(len(grams & self.rows[i]) / len(grams | self.rows[i]) >= .85 for i in candidates if grams | self.rows[i])


def select_rows(rows, prior, *, per_type=100, seed='shared-graph-validation-v1'):
    titles, hashes, ids, questions = set(), set(), set(), set()
    near = NearQuestions()
    for row in prior:
        ids.add(row['id'])
        questions.add(normalize(row['question']))
        near.add(row['question'])
        context = row['context']
        context = zip(context['title'], context['sentences']) if isinstance(context, dict) else context
        for title, sentences in context:
            titles.add(normalize(title))
            hashes.add(content_hash(normalize(' '.join(sentences))))
    eligible, excluded = [], []
    for row in rows:
        reason = None
        try:
            value = normalized(row)
        except (ValueError, KeyError, TypeError):
            reason, value = 'invalid_publisher_support_locator', None
        if value:
            reason = ('previous_question' if row['id'] in ids or normalize(row['question']) in questions
                      else 'previous_candidate_title' if any(normalize(d['title']) in titles for d in value['documents'])
                      else 'previous_candidate_text' if any(content_hash(normalize(d['text'])) in hashes for d in value['documents'])
                      else 'near_duplicate_question' if near.matches(row['question'])
                      else 'empty_answer' if not isinstance(row.get('answer'), str) or not row['answer'].strip()
                      else 'unsupported_type' if value['type'] not in ('comparison', 'bridge') else None)
        if reason:
            excluded.append({'id': row['id'], 'reason': reason})
        else:
            eligible.append({**value, 'reference_answer': row['answer']})
    selected = []
    selected_near = NearQuestions()
    for kind in ('comparison', 'bridge'):
        candidates = sorted((row for row in eligible if row['type'] == kind), key=lambda row: content_hash([seed, row['id']]))
        chosen = []
        for row in candidates:
            if selected_near.matches(row['question']):
                excluded.append({'id': row['id'], 'reason': 'near_duplicate_selected_question'})
                continue
            chosen.append(row)
            selected_near.add(row['question'])
            if len(chosen) == per_type:
                break
        if len(chosen) != per_type:
            raise ValueError(f'Insufficient source-disjoint {kind} questions: {len(chosen)}/{per_type}; no silent quota reduction')
        selected += chosen
    return selected, excluded, {'prior_rows': len(prior), 'eligible_types': dict(Counter(row['type'] for row in eligible)),
                                'prior_candidate_titles': len(titles), 'prior_candidate_text_hashes': len(hashes)}


def prepare():
    old = sorted(set(known_files(ROOT) + list((ROOT / 'data/large_local_studies').glob('*/inputs/*/*.json'))))
    old = [path for path in old if not path.name.endswith('.metadata.json')]
    config = {'dataset': read(ROOT / 'research/configs/large_local_v1.json')['dataset'],
              'sampling': {'validation': {'start': 11500, 'stop': 21500}}, 'per_type': 100,
              'seed': 'shared-graph-validation-v1', 'near_question_trigram_jaccard': .85}
    spec = {'scope': 'validation_only_not_independent_final_test', 'config': config,
            'prior_sources': {path.relative_to(ROOT).as_posix(): sha256(path) for path in old},
            'source_sha256': sha256(Path(__file__)), 'fetch_sha256': sha256(ROOT / 'research/autonomous_dataset.py'),
            'selection_reads_algorithm_scores': False, 'final_test_accessed': False,
            'dedup': 'exclude any historical candidate title, normalized paragraph hash, question ID/text or near question; record all read rows',
            'reference_origin': 'publisher human annotation with autonomous locator/duplication integrity audit'}
    ident = content_hash(spec)[:24]
    folder = ROOT / 'data/reproduction_local/cohorts' / ident
    protocol = {'id': ident, 'spec': spec, 'frozen_at': now(), 'paid_api_requests': 0}
    if (folder / 'protocol.json').exists():
        protocol = read(folder / 'protocol.json')
        if protocol['spec'] != spec:
            raise ValueError('Validation data protocol changed')
    else:
        write_json(folder / 'protocol.json', protocol)
        source_path = folder / 'source_original/shared_graph_dataset.py'
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_text(Path(__file__).read_text('utf-8'), encoding='utf-8')
    if (folder / 'dataset.json').exists():
        manifest = read(folder / 'dataset.json')
        if any(sha256(folder / name) != expected for name, expected in manifest['files'].items()):
            raise ValueError('Frozen validation artifacts changed')
        write_json(ROOT / 'research/completion/validation_cohort.json', manifest)
        return manifest
    prior = [entry['row'] for path in old for entry in read(path)['rows']]
    rows = fetch(folder, protocol, 'validation')
    selected, excluded, audit = select_rows(rows, prior, per_type=config['per_type'], seed=config['seed'])
    questions = [{key: row[key] for key in ('id', 'question', 'type', 'documents')} for row in selected]
    references = {row['id']: {key: row[key] for key in ('reference_answer', 'gold_documents', 'supporting_facts')} for row in selected}
    # One corpus shared across all questions. No answer or support label enters it.
    documents = {}
    for question in questions:
        for doc in question['documents']:
            key = content_hash([doc['title'], doc['sentences']])[:32]
            documents[key] = {**doc, 'id': key, 'origin_title': doc['id']}
    for name, value in (('questions.json', questions), ('references.json', references), ('documents.json', list(documents.values())), ('exclusions.json', excluded)):
        write_json(folder / name, value)
    manifest = {'id': ident, 'folder': folder.relative_to(ROOT).as_posix(), 'state': 'prepared', 'n': len(questions),
                'types': dict(Counter(row['type'] for row in questions)), 'shared_documents': len(documents),
                'raw_rows_accessed': len(rows), 'history': audit, 'excluded_reasons': dict(Counter(row['reason'] for row in excluded)),
                'label_origin': spec['reference_origin'], 'final_test_accessed': False, 'paid_api_requests': 0,
                'files': {name: sha256(folder / name) for name in ('questions.json', 'references.json', 'documents.json', 'exclusions.json')},
                'created_at': now()}
    write_json(folder / 'dataset.json', manifest)
    write_json(ROOT / 'research/completion/validation_cohort.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    print(json.dumps(prepare(), ensure_ascii=False))


if __name__ == '__main__':
    main()
