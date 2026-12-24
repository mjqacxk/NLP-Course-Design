"""Run remaining local stages sequentially with visible durable checkpoints."""
import json
import subprocess
import sys
import time

from research.course_rounds import frozen
from research.reproduction_io import now, write_json


def main():
    parent, _, _ = frozen()
    pointer = parent / 'unit-bank-pointer.json'
    state = {'started_at': now(), 'paid_api_cap': 0, 'stages': {}}
    while True:
        unit = parent / 'unit_bank' / json.loads(pointer.read_text('utf-8'))['id']
        if (unit / 'status.json').exists():
            break
        log = (parent.parent / 'unit-bank-run.log').read_text('utf-8', errors='replace')
        if 'Traceback (most recent call last)' in log:
            raise RuntimeError('Unit bank stopped; inspect retained errors before continuing')
        time.sleep(5)
    for name, args in (
        ('chapters', ['research.course_round_chapters']),
        ('study_prepare', ['research.course_round_study', 'prepare']),
        ('comparison', ['research.course_round_study', 'run']),
        ('role_confirmation', ['research.course_role_confirmation']),
        ('http_performance', ['research.course_round_study', 'http']),
        ('refusals', ['research.course_round_study', 'refusals']),
    ):
        state['stages'][name] = {'state': 'running', 'started_at': now()}
        write_json(parent / 'pipeline.json', state)
        with (parent / (name + '.log')).open('w', encoding='utf-8') as log:
            result = subprocess.run([sys.executable, '-X', 'utf8', '-m', *args], stdout=log, stderr=subprocess.STDOUT)
        state['stages'][name].update(state='completed' if result.returncode == 0 else 'failed', exit_code=result.returncode, finished_at=now())
        write_json(parent / 'pipeline.json', state)
        if result.returncode:
            raise RuntimeError('Stage failed without automatic retries: ' + name)
    state['finished_at'] = now()
    write_json(parent / 'pipeline.json', state)


if __name__ == '__main__':
    main()
