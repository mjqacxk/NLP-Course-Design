"""Independently recheck frozen sources, selection, rankings and metrics. No network."""

import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from research.evidence_selection_study import normalized
from research.evidence_selector import hotpot_rankings, normalize
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256, write_json


def read(path):
    return json.loads(path.read_text('utf-8'))


def verify(root=ROOT):
    root = Path(root)
    status = read(root / 'research/evidence_selection/status.json')
    folder = root / status['relative_folder']
    protocol = read(folder / 'protocol.json')
    assert content_hash(protocol['spec'])[:24] == protocol['id'] == status['protocol_id']
    for name, digest in protocol['spec']['code_sha256'].items():
        assert sha256(root / name) == digest, name
    config = protocol['spec']['config']
    sources = {}
    page_count = 0
    for split in ('training', 'validation'):
        records = []
        for metadata in status['dataset_manifests'][split]['pages']:
            offset = int(parse_qs(urlparse(metadata['url']).query)['offset'][0])
            body = folder / 'inputs' / (split + '-pages') / f'{offset}.body.json'
            assert metadata['revision'] == config['dataset']['revision']
            assert sha256(body) == metadata['sha256']
            payload = read(body)
            assert payload['num_rows_total'] == config['dataset'][split]['expected_total'] and not payload['partial']
            assert not any(row.get('truncated_cells') for row in payload['rows'])
            records.extend(row['row'] for row in payload['rows'])
            page_count += 1
        assert len(records) == config['dataset'][split]['rows']
        assert content_hash(records) == status['dataset_manifests'][split]['rows_sha256']
        sources[split] = {row['id']: row for row in records}
        assert len(sources[split]) == len(records)
    groups = {}
    recomputed = 0
    facts = 0
    for phase, split in [('development', 'training'), ('external_validation', 'validation')]:
        inputs = read(folder / phase / 'inputs.json')
        summary = read(folder / phase / 'summary.json')
        assert content_hash(inputs) == summary['input_hash']
        raw = folder / phase / 'raw.jsonl'
        assert sha256(raw) == summary['raw_sha256']
        results = [json.loads(line) for line in raw.read_text('utf-8').splitlines()]
        assert [row['id'] for row in inputs] == [row['id'] for row in results]
        for original, result in zip(inputs, results):
            assert normalized(sources[split][original['id']]) == original
            rankings, _ = hotpot_rankings(original['question'], original['documents'])
            assert rankings == result['rankings']
            gold = set(original['gold_documents'])
            for method, selected in rankings.items():
                expected = float(all(title in selected for title in gold))
                assert expected == result['metrics'][method]['joint_supporting_paragraph_hit_at_2']
                recall = sum(title in selected for title in gold) / len(gold)
                assert recall == result['metrics'][method]['supporting_paragraph_recall_at_2']
            facts += len(original['supporting_facts'])
            recomputed += 1
        groups[phase] = inputs
    dev_titles = {normalize(doc['title']) for row in groups['development'] for doc in row['documents']}
    val_titles = {normalize(doc['title']) for row in groups['external_validation'] for doc in row['documents']}
    assert not dev_titles & val_titles
    assert protocol['frozen_at'] <= status['selection_frozen_at'] <= status['first_validation_access_at']
    assert status['fresh_external_within_local_logged_workflow'] and not status['prior_other_study_exposures']
    result = {'protocol_id': protocol['id'], 'raw_pages_verified': page_count, 'dataset_revision': config['dataset']['revision'],
              'rankings_and_metrics_recomputed': recomputed, 'published_support_fact_locators_verified': facts,
              'source_title_overlap_development_validation': 0, 'model_requests': 0,
              'frozen_before_validation': True, 'verifier_sha256': sha256(Path(__file__))}
    write_json(root / 'research/evidence_selection/verification.json', result)
    return result


if __name__ == '__main__':
    print(json.dumps(verify(), ensure_ascii=False))
