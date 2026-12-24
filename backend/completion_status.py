"""Readonly completion-roadmap and actual local preflight progress."""

import json
import re
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import psutil


def read(path):
    for attempt in range(5):
        try:
            return json.loads(path.read_text('utf-8'))
        except FileNotFoundError:
            return {}
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(.01 * (attempt + 1))


def paper_progress(root):
    pointer = read(root / 'research/completion/paper_study_pointer.json')
    if not pointer:
        return {}
    ident = pointer.get('id', '')
    if not re.fullmatch('[0-9a-f]{24}', ident):
        raise ValueError('Invalid local paper-study identity')
    ledger = root / 'data/reproduction_local/paper_studies' / ident / 'tasks.sqlite'
    summary = read(root / 'research/completion/paper_study_status.json')
    if not ledger.exists():
        return summary
    with closing(sqlite3.connect(ledger.as_uri() + '?mode=ro', uri=True, timeout=5)) as db:
        states = dict(db.execute('SELECT state,count(*) FROM tasks GROUP BY state'))
    total = sum(states.values())
    finished = sum(states.get(state, 0) for state in ('completed', 'failed'))
    return {**summary, 'id': ident, 'planned_tasks': total, 'finished_tasks': finished,
            'failed_tasks': states.get('failed', 0), 'states': states,
            'complete': total == 17500 and finished == total, 'read_from_live_task_board': True}


def controller_liveness(pid, root):
    try:
        process = psutil.Process(pid)
        if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
            return False
        # A reused PID must not keep an obsolete "running" badge alive.
        return (process.name().lower() in ('powershell.exe', 'pwsh.exe', 'powershell', 'pwsh')
                and Path(process.cwd()).resolve() == root.resolve()
                and 'run_local_research_queue.ps1' in ' '.join(process.cmdline()))
    except (psutil.NoSuchProcess, ValueError):
        return False
    except (psutil.AccessDenied, OSError):
        return None


def scheduler_progress(root):
    value = read(root / 'research/completion/local_scheduler.json')
    if not value or value.get('state') not in ('running', 'starting', 'waiting_for_existing_worker'):
        return value
    live = controller_liveness(value.get('process_id', -1), root)
    return {**value, 'recorded_state': value['state'], 'controller_live': live,
            'state': 'interrupted_process_missing' if live is False else value['state'],
            'liveness_check': 'verified_process_identity' if live is not None else 'permission_or_observation_unavailable'}


def confirmation_progress(root, source):
    pointer = read(root / 'research/completion' / ('confirmation_' + source + '_study_pointer.json'))
    if not pointer:
        return {}
    ident = pointer.get('id', '')
    if not re.fullmatch('[0-9a-f]{24}', ident):
        raise ValueError('Invalid independent-study identity')
    folder = root / 'data/reproduction_local/confirmation_studies' / ident
    protocol = read(folder / 'protocol.json')
    if protocol.get('id') != ident:
        raise ValueError('Independent-study protocol identity differs')
    spec = protocol['spec']
    summary = read(folder / 'summary.json')
    primary = len(list((folder / 'primary').glob('*.json')))
    secondary = len(list((folder / 'secondary').glob('*.json')))
    return {**summary, 'id': ident, 'source': source, 'primary_outcomes': primary,
            'primary_planned': spec['questions'] * len(spec['methods']), 'secondary_outcomes': secondary,
            'secondary_planned': len(spec['secondary_subset_ids']) * len(spec['methods']),
            'read_from_actual_result_files': True, 'independent_effect_confirmed': False}


def course_progress(root):
    completion = root / 'research/completion'
    pointer = read(completion / 'course_source_pointer.json')
    if not pointer:
        return {}
    ident = pointer.get('id', '')
    if not re.fullmatch('[0-9a-f]{24}', ident):
        raise ValueError('Invalid course source identity')
    source = root / 'data/reproduction_local/course_sources' / ident
    quality = read(source / 'source_quality.json')
    dispatch = read(completion / 'course_dispatch_status.json')
    result = {'source_id': ident, 'candidate_pages': len(read(source / 'sources.json')),
              'textual_pages': len(read(source / 'textual_corpus_sources.json')),
              'drafting_pages': len(read(source / 'question_drafting_sources.json')),
              'original_previews': len(list((source / 'previews').glob('*.png'))),
              'layout_reviewed_pages': quality.get('original_page_layouts_inspected', 0),
              'reserved_refusal_pages': len(read(source / 'withheld_sources.json')),
              'drafts_recorded': 0, 'critics_recorded': 0, 'answerable_silver_frozen': 0, 'refusals_frozen': 0,
              'answerable_target': 50, 'refusal_target': 20, 'answers_recorded': 0, 'answers_planned': 630,
              'grades_recorded': 0, 'grades_planned': 1260, 'analysis_recorded': False, 'human_gold': False,
              'state': dispatch.get('state', 'source_materials_ready'), 'current_component': (dispatch.get('action') or {}).get('command'),
              'revision_required': dispatch.get('state') == 'label_revision_required'}
    labels = read(completion / 'course_review_pointer.json')
    if labels:
        label_id = labels.get('id', '')
        if not re.fullmatch('[0-9a-f]{24}', label_id):
            raise ValueError('Invalid course label identity')
        folder = root / 'data/reproduction_local/course_reviews' / label_id
        if read(folder / 'protocol.json').get('id') != label_id:
            raise ValueError('Course label protocol identity differs')
        dataset = read(folder / 'dataset.json')
        result.update(drafts_recorded=len(list((folder / 'drafts').glob('*.json'))),
                      critics_recorded=len(list((folder / 'reviews').glob('*.json'))),
                      answerable_silver_frozen=dataset.get('answerable_silver', 0),
                      refusals_frozen=dataset.get('separate_scope_refusals', 0))
    if study := confirmation_progress(root, 'course_silver'):
        folder = root / 'data/reproduction_local/confirmation_studies' / study['id']
        grades = len(list((folder / 'grades').glob('*.json')))
        result.update(answers_recorded=study['primary_outcomes'], answers_planned=study['primary_planned'],
                      grades_recorded=grades, grades_planned=2 * study['primary_planned'],
                      analysis_recorded=(study['primary_outcomes'] == study['primary_planned'] and grades == 2 * study['primary_planned']
                                         and read(folder / 'course_analysis.json').get('complete') is True))
    return result


def inventory(root):
    plan = read(root / 'research/completion/roadmap.json')
    pointer = read(root / 'research/completion/preflight_pointer.json')
    summary = {}
    if pointer:
        ident = pointer.get('id', '')
        if not re.fullmatch('[0-9a-f]{24}', ident):
            raise ValueError('Invalid local preflight identity')
        folder = root / 'data/reproduction_local' / ident
        protocol = read(folder / 'protocol.json')
        if protocol.get('id') != ident:
            raise ValueError('Preflight protocol identity differs')
        summary = read(folder / 'summary.json')
        summary.update(graph_documents_indexed=len(list((folder / 'indexed').glob('*.json'))),
                       dense=read(folder / 'dense_complete.json'),
                       query_records=len(list((folder / 'queries').glob('*.json'))))
        ledger = folder / 'inference/ledger.sqlite'
        if ledger.is_file():
            with closing(sqlite3.connect(ledger.as_uri() + '?mode=ro', uri=True, timeout=5)) as db:
                count, inputs, outputs = db.execute('SELECT count(*),coalesce(sum(input_reserve),0),coalesce(sum(output_reserve),0) FROM requests').fetchone()
                states = dict(db.execute('SELECT state,count(*) FROM requests GROUP BY state').fetchall())
            summary['usage'] = {**summary.get('usage', {}), 'requests': count, 'input_tokens_charged': inputs,
                                'output_tokens_charged': outputs, 'states': states, 'read_from_live_ledger': True}
    validation = read(root / 'research/completion/local_preflight_validation.json')
    indexes = [read(path) for path in sorted((root / 'research/completion').glob('public_index_*.json'))]
    development = read(root / 'research/completion/development_selector_status.json')
    analysis = read(root / 'research/completion/development_recomputed_analysis.json')
    graph_indexes = [read(path) for path in sorted((root / 'research/completion').glob('graphrag_public_*.json'))
                     if not path.name.endswith('_pointer.json')]
    external = read(root / 'research/completion/secondary_benchmark_resources.json')
    secondary = read(root / 'research/completion/secondary_model_preselection.json')
    preregistration = read(root / 'research/completion/validation_analysis_protocol.json')
    confirmation = read(root / 'research/completion/independent_confirmation_protocol.json')
    milestones = [dict(row) for row in plan.get('milestones', [])]
    for row in milestones:
        if row['id'] == 'M1':
            row['status'] = 'running'
        elif row['id'] == 'M2':
            row['status'] = 'complete' if validation.get('local_execution_ready') else 'running'
        elif row['id'] == 'M3' and indexes:
            row['status'] = 'running'
        elif row['id'] == 'M4' and development:
            row['status'] = 'running'
    return {'milestones': milestones, 'alignment': read(root / 'research/completion/method_alignment.json'),
            'preflight': summary, 'graphrag': read(root / 'research/completion/graphrag_local_status.json'),
            'rq': read(root / 'research/completion/rq_local_status.json'),
            'pipeline': read(root / 'research/completion/preflight_pipeline.json'),
            'query_profile': read(root / 'research/completion/query_profile_status.json'),
            'audit': read(root / 'research/completion/preflight_audit.json'),
            'representative': read(root / 'research/completion/representative_status.json'),
            'local_validation': validation, 'public_indexes': indexes,
            'validation_cohort': read(root / 'research/completion/validation_cohort.json'),
            'validation_study': read(root / 'research/completion/validation_study_status.json'),
            'development': development,
            'development_analysis': {key: analysis.get(key) for key in ('complete', 'questions', 'outcomes',
                                        'primary_comparisons', 'citation_support_noninferiority', 'independent_effect_confirmed')},
            'paper_questions': read(root / 'research/completion/paper_questions_status.json'),
            'paper_study': paper_progress(root),
            'paper_dispatch': read(root / 'research/completion/paper_dispatch_status.json'),
            'legal_update': read(root / 'research/completion/legal_incremental_status.json'),
            'external_benchmark': {key: external.get(key) for key in ('repository', 'revision', 'dataset_rows_parsed', 'external_cohort_selected', 'resource_manifest_sha256')},
            'secondary_model': {key: secondary.get(key) for key in ('upstream', 'downloaded', 'runtime_verified', 'verified_sha256')},
            'independent_confirmation': {'analysis_preregistered': bool(preregistration), 'analysis_id': preregistration.get('id'),
                    'validation_answers_at_preregistration': preregistration.get('validation_answers_at_freeze'),
                    'final_candidate_frozen': bool(confirmation), 'final_candidate_protocol_id': confirmation.get('id'),
                    'planned_primary_questions': confirmation.get('spec', {}).get('questions'),
                    'execution_preparation': read(root / 'research/completion/confirmation_execution_preparation.json'),
                    'dispatch': read(root / 'research/completion/confirmation_dispatch_status.json'),
                    'studies': [value for source in ('hotpotqa', '2wikimultihopqa') if (value := confirmation_progress(root, source))],
                    'hotpot_dataset': read(root / 'research/completion/confirmation_hotpotqa_dataset.json'),
                    'external_dataset': read(root / 'research/completion/confirmation_2wikimultihopqa_dataset.json')},
            'graphrag_public_indexes': graph_indexes,
            'course_transfer': course_progress(root),
            'scheduler': scheduler_progress(root),
            'strict_numeric_reproduction_complete': False,
            'scope': 'Local preflight, full-corpus indexing, formal paper comparisons and independent-effect studies have separate acceptance and planned denominators',
            'paid_api_requests': 0}
