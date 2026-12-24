"""Resume after the explicitly recorded chapter-isolation recovery."""
import subprocess
import sys

from research.course_rounds import frozen, read_json
from research.reproduction_io import now, write_json


def main():
    parent, _, _ = frozen()
    state = read_json(parent / 'pipeline.json')
    state['stages']['chapters_recovery'] = {'state': 'completed', 'finished_at': now(), 'original_failure_retained': True,
        'registry': 'data/course_chapters/active.json'}
    for name, args in (
        ('study_prepare', ['research.course_round_study', 'prepare']),
        ('comparison', ['research.course_study_serialization']),
        ('role_confirmation', ['research.course_role_confirmation']),
        ('http_performance', ['research.course_round_study', 'http']),
        ('refusals', ['research.course_round_study', 'refusals']),
    ):
        previous = state['stages'].get(name)
        if previous and previous['state'] == 'completed':
            continue
        state['stages'][name] = {'state': 'running', 'started_at': now(), 'previous_attempts': [previous] if previous else []}
        write_json(parent / 'pipeline.json', state)
        with (parent / (name + ('-resume.log' if previous else '.log'))).open('w', encoding='utf-8') as log:
            result = subprocess.run([sys.executable, '-X', 'utf8', '-m', *args], stdout=log, stderr=subprocess.STDOUT)
        state['stages'][name].update(state='completed' if result.returncode == 0 else 'failed', exit_code=result.returncode, finished_at=now())
        write_json(parent / 'pipeline.json', state)
        if result.returncode:
            raise RuntimeError('Stage failed, raw outputs retained: ' + name)
    state['finished_at'] = now()
    write_json(parent / 'pipeline.json', state)


if __name__ == '__main__':
    main()
