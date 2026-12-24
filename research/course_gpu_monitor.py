"""Sample whole-machine resources during the isolated HTTP benchmark."""
import shutil
import subprocess
import time

import psutil

from research.course_rounds import frozen, read_json
from research.reproduction_io import now, write_json


def monitor():
    parent, _, _ = frozen()
    executable = shutil.which('nvidia-smi')
    samples = []
    while True:
        state = read_json(parent / 'pipeline.json')
        phase = state.get('stages', {}).get('http_performance', {}).get('state')
        if phase == 'completed' or phase == 'failed':
            break
        if phase == 'running':
            row = {'at': now(), 'cpu_percent': psutil.cpu_percent(), 'system_memory_percent': psutil.virtual_memory().percent}
            if executable:
                result = subprocess.run([executable, '--query-gpu=name,memory.total,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
                row['gpu_csv'] = result.stdout.strip() if result.returncode == 0 else 'unavailable'
            samples.append(row)
            write_json(parent / 'resource-samples.json', {'interval_s': 2, 'scope': 'whole-machine sampled usage, not instantaneous device peak', 'samples': samples})
        time.sleep(2)
    write_json(parent / 'resource-samples.json', {'interval_s': 2, 'scope': 'whole-machine sampled usage, not instantaneous device peak', 'samples': samples, 'finished_at': now()})


if __name__ == '__main__':
    monitor()
