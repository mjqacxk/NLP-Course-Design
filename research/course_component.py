"""Execute one finite local course stage selected by the read-only dispatcher."""

import argparse
import asyncio
import json
from pathlib import Path

from research import course_analysis, course_grade, course_silver, course_study
from research.confirmation_study import run_prepared
from research.course_sources import read
from research.public_benchmark import ROOT
from research.reproduction_io import now, write_json

COMMANDS = {'prepare_labels', 'drafts', 'reviews', 'freeze_labels', 'prepare_index', 'dense', 'graph', 'primary', 'grades', 'analyze'}


def execute(action, root=ROOT):
    root = Path(root)
    command, limit = action.get('command'), action.get('limit')
    if command not in COMMANDS or type(limit) is not int or not 1 <= limit <= 90:
        raise ValueError('Unknown or unbounded course component')
    if command == 'prepare_labels':
        folder, _, _, _, _ = course_silver.prepare(root)
        return {'id': folder.name, 'prepared': True, 'new_model_requests': 0}
    if command in ('drafts', 'reviews'):
        return course_silver.run(command, limit=limit, root=root)
    if command == 'freeze_labels':
        try:
            return course_silver.freeze(root)
        except ValueError as error:
            if not str(error).startswith(('Insufficient independently prompted Silver approvals;', 'Approved course Silver does not meet')):
                raise
            folder, _, _, _, _ = course_silver.prepare(root)
            pending = {'study_id': folder.name, 'reason': str(error), 'state': 'label_revision_required',
                       'human_gold': False, 'dataset_frozen': False, 'model_requests': 0,
                       'other_research_work_may_continue': True, 'recorded_at': now()}
            write_json(root / 'research/completion/course_label_revision_required.json', pending)
            return pending
    if command == 'grades':
        return course_grade.run(limit=limit, root=root)
    if command == 'analyze':
        return course_analysis.recompute(root)
    folder, spec, documents, sources = course_study.prepare(root)
    if command == 'prepare_index':
        return {'id': folder.name, 'textual_pages': len(documents), 'new_model_requests': 0}
    return asyncio.run(run_prepared(folder, spec, documents, sources, command, limit=limit, root=root))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action-file', required=True)
    args = parser.parse_args()
    dispatch = read(Path(args.action_file))
    if dispatch.get('paid_api_requests') != 0:
        parser.error('The course component only accepts local zero-paid-API dispatch')
    print(json.dumps(execute(dispatch.get('action') or {}), ensure_ascii=False))
