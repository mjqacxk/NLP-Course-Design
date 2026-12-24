"""Adopt a local short-answer reader only after completed independent verification."""

import argparse
import json
import re
from pathlib import Path

from backend.config import ROOT
from research.chronology_study import STRONG_SYSTEM
from research.local_qa_study import LocalClient, SYSTEM, parse
from research.paper_protocol import content_hash


def read(path):
    return json.loads(path.read_text('utf-8')) if path.is_file() else {}


def profile(root=ROOT):
    protocol = read(root / 'research/reader_confirmation/protocol.json')
    ident = protocol.get('id', '')
    folder = root / 'data/reader_confirmations' / ident
    summary = read(folder / 'summary.json') if re.fullmatch('[0-9a-f]{24}', ident) else {}
    verification = read(folder / 'verification.json') if summary else {}
    promote = bool(summary.get('complete') and summary.get('criterion_met')
                   and verification.get('method_outcomes_verified') == summary.get('planned_tasks')
                   and verification.get('same_retrieved_evidence_and_generator_settings') is True
                   and protocol['spec']['candidate_system_sha256'] == content_hash(STRONG_SYSTEM))
    system = STRONG_SYSTEM if promote else SYSTEM
    return {'reader': 'subject_and_answer_type_aware' if promote else 'original_reader',
            'promoted_after_independent_confirmation': promote, 'confirmation_id': ident or None,
            'model': 'qwen3-4b-q4km', 'system_prompt': system, 'system_sha256': content_hash(system),
            'scope': 'local short-answer research; existing frozen experiments and native LightRAG synthesis unchanged',
            'max_output_tokens': 192, 'paid_api': False, 'algorithm_novelty_claimed': False}


def ask(root, request):
    if not isinstance(request.get('question'), str) or not request['question'].strip():
        raise ValueError('Question is required')
    evidence = request.get('evidence')
    if not isinstance(evidence, list) or not evidence or any(not isinstance(row.get('id'), str) or not isinstance(row.get('text'), str) for row in evidence):
        raise ValueError('Original evidence with stable sentence IDs is required')
    if len({row['id'] for row in evidence}) != len(evidence):
        raise ValueError('Duplicate original sentence IDs')
    selected = profile(root)
    messages = [{'role': 'system', 'content': selected['system_prompt']},
                {'role': 'user', 'content': json.dumps({'question': request['question'], 'evidence': evidence}, ensure_ascii=False)}]
    client = LocalClient(root / 'data/local_reader_sessions')
    text, receipt = client.invoke(messages, output_tokens=192, task_kind='local_short_answer')
    return {'answer': parse(text, evidence), 'profile': {key: value for key, value in selected.items() if key != 'system_prompt'},
            'receipt': receipt, 'evidence': evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path)
    args = parser.parse_args()
    if args.request:
        print(json.dumps(ask(ROOT, read(args.request)), ensure_ascii=False))
    else:
        print(json.dumps(profile(), ensure_ascii=False))


if __name__ == '__main__':
    main()
