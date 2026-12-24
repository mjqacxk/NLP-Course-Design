import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest


@pytest.mark.skipif(os.name != 'nt', reason='Exercises Windows file sharing and atomic replacement')
def test_progress_snapshot_survives_concurrent_reader_without_torn_json(tmp_path):
    shell = shutil.which('pwsh') or shutil.which('powershell')
    if not shell:
        pytest.skip('PowerShell not available')
    path = tmp_path / 'progress.json'
    path.write_text('{"counter":-1}', encoding='utf-8')
    errors = []
    stop = threading.Event()

    def reader():
        while not stop.is_set():
            try:
                with path.open(encoding='utf-8') as stream:
                    json.load(stream)
                    time.sleep(.003)
            except OSError:
                pass
            except ValueError as error:
                errors.append(str(error))
            time.sleep(.001)

    worker = threading.Thread(target=reader)
    worker.start()
    env = {**os.environ, 'NLP_QUEUE_IO_TEST_PATH': str(path),
           'NLP_QUEUE_IO_HELPER': str(Path(__file__).resolve().parents[1] / 'scripts/local_queue_io.ps1')}
    script = ('. $env:NLP_QUEUE_IO_HELPER; for ($i=0; $i -lt 32; $i++) {'
              'Write-QueueSnapshot -Path $env:NLP_QUEUE_IO_TEST_PATH -Value @{counter=$i} -WriterId regression | Out-Null}; '
              'Write-Output "writer-continued"')
    try:
        result = subprocess.run([shell, '-NoProfile', '-Command', script], env=env,
                                capture_output=True, text=True, timeout=40)
    finally:
        stop.set()
        worker.join(timeout=2)
    assert result.returncode == 0, result.stderr
    assert 'writer-continued' in result.stdout
    # A bounded deferral is allowed while a reader owns a non-delete-sharing
    # Windows handle. Once it closes, the next snapshot must publish fully.
    flush = ('. $env:NLP_QUEUE_IO_HELPER; '
             'if (-not (Write-QueueSnapshot -Path $env:NLP_QUEUE_IO_TEST_PATH '
             '-Value @{counter=32} -WriterId regression)) {throw "Final publish failed"}')
    finished = subprocess.run([shell, '-NoProfile', '-Command', flush], env=env,
                              capture_output=True, text=True, timeout=10)
    assert finished.returncode == 0, finished.stderr
    assert json.loads(path.read_text('utf-8'))['counter'] == 32
    assert not errors


@pytest.mark.skipif(os.name != 'nt', reason='Exercises Windows non-delete-sharing handles')
def test_locked_status_file_defers_snapshot_without_terminating_work(tmp_path):
    shell = shutil.which('pwsh') or shutil.which('powershell')
    if not shell:
        pytest.skip('PowerShell not available')
    path = tmp_path / 'locked.json'
    path.write_text('{"counter":0}', encoding='utf-8')
    env = {**os.environ, 'NLP_QUEUE_IO_TEST_PATH': str(path),
           'NLP_QUEUE_IO_HELPER': str(Path(__file__).resolve().parents[1] / 'scripts/local_queue_io.ps1')}
    script = ('. $env:NLP_QUEUE_IO_HELPER; '
              '$ok=Write-QueueSnapshot -Path $env:NLP_QUEUE_IO_TEST_PATH '
              '-Value @{counter=1} -WriterId held -MaxAttempts 1; '
              'if ($ok) {throw "Expected a held-file deferral"}; Write-Output "worker-continues"')
    with path.open(encoding='utf-8'):
        result = subprocess.run([shell, '-NoProfile', '-Command', script], env=env,
                                capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert 'worker-continues' in result.stdout
    assert json.loads(path.read_text('utf-8'))['counter'] == 0
