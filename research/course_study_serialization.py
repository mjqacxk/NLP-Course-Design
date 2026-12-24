"""Neutral serialization recovery; retain frozen study code, vectors and all requests."""
import argparse
import json

from research import course_round_study as study
from research.course_rounds import frozen, read_json
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def main(replay=False):
    parent, _, _ = frozen()
    target = parent / 'study' / read_json(parent / 'study-pointer.json')['id']
    spec = {'adapter_sha256': sha256(ROOT / 'research/course_study_serialization.py'),
            'study_protocol_sha256': sha256(target / 'protocol.json'),
            'reason': 'Convert NumPy arrays/scalars to JSON primitives only; prompts, selection, scores and caps unchanged.',
            'failed_attempt_retained': 'comparison.log; successful vector receipts reused without new requests'}
    path = target / 'serialization-recovery.json'
    if path.exists() and read_json(path)['spec'] != spec:
        raise ValueError('Serialization adapter changed')
    if not path.exists():
        write_json(path, {'spec': spec, 'at': now()})

    def serializable(path, data):
        value = json.loads(json.dumps(data, default=lambda obj: obj.tolist()))
        write_json(path, value)
    study.write_json = serializable
    print(study.run(target, replay=replay)['summaries'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', action='store_true')
    main(parser.parse_args().replay)
