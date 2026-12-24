"""Run the pinned GraphRAG CLI init and configuration dryrun without networking."""

import contextlib
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import runpy
import socket
import sys
import uuid
from datetime import datetime, timezone


def main():
    if importlib.metadata.version('graphrag') != '0.3.6':
        raise RuntimeError('Run with the isolated GraphRAG 0.3.6 Python')
    root = Path(__file__).resolve().parents[1]
    workspace = root / 'tmp/independent_baselines' / ('cli-' + uuid.uuid4().hex)
    workspace.mkdir(parents=True)
    for name in list(os.environ):
        if 'API_KEY' in name or name.startswith('AZURE_'):
            del os.environ[name]
    os.environ['GRAPHRAG_API_KEY'] = 'offline-placeholder-no-credentials'
    attempts = []

    def deny(_socket, address):
        attempts.append(str(address))
        raise RuntimeError('Network disabled during CLI preflight')

    socket.socket.connect = deny
    socket.socket.connect_ex = deny
    stages = []
    for stage, arguments in [('init', ['--init']), ('configuration_dryrun', ['--dryrun'])]:
        # In the unmodified 0.3.6 source --skip-validations ENABLES model tests.
        # Omit it; run_cli returns at dryrun before starting the index pipeline.
        sys.argv = ['graphrag.index', '--root', str(workspace), '--reporter', 'none', *arguments]
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            try:
                runpy.run_module('graphrag.index', run_name='__main__')
            except SystemExit as error:
                if error.code not in (0, None):
                    raise RuntimeError(f'{stage} failed: {output.getvalue()}') from error
        (workspace / f'{stage}.log').write_text(output.getvalue(), encoding='utf-8')
        stages.append(stage)
    if attempts:
        raise RuntimeError('CLI attempted networking')
    result = {
        'checked_at': datetime.now(timezone.utc).isoformat(),
        'package': 'graphrag==0.3.6', 'stages_passed': stages,
        'workspace': workspace.relative_to(root).as_posix(),
        'external_connections_attempted': 0, 'model_api_requests': 0,
        'real_corpus_index_built': False,
        'scope': 'Official CLI initialization and configuration dryrun only; no index pipeline executed.',
        'upstream_skip_validations_flag': 'Omitted: unmodified v0.3.6 calls live model validation when this flag is true.',
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'generated_prompts': len(list((workspace / 'prompts').glob('*.txt'))),
    }
    destination = root / 'research/independent_baselines/graphrag-cli-preflight.json'
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
