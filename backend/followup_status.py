"""Read completed matched-budget experiments from hash-bound result pointers."""

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from backend.parsing import digest


def followup_snapshot(root):
    root = Path(root).resolve()
    output = {}
    proof = None
    proof_pointer = root / 'research/followup-release.json'
    if proof_pointer.is_file():
        record = json.loads(proof_pointer.read_text('utf-8'))
        path = (root / record['path']).resolve()
        if not path.is_relative_to(root / 'research/followup_checks') or digest(path) != record['sha256']:
            raise HTTPException(409, '后续实验核对记录不一致')
        proof = json.loads(path.read_text('utf-8'))
        if not proof.get('passed'):
            raise HTTPException(409, '后续实验未通过核对')
    for name in ('course_reader_fair', 'course_line_reader', 'course_bridge_validation', 'paper_equal_supplement'):
        base = root / 'research' / name
        pointer = base / 'active.json'
        if not pointer.is_file():
            continue
        record = json.loads(pointer.read_text('utf-8'))
        folder = (root / record['folder']).resolve()
        if not folder.is_relative_to(base.resolve()) or folder == base.resolve():
            raise HTTPException(409, '实验结果路径无效')
        result = folder / 'results.json'
        if not result.is_file() or digest(result) != record['results_sha256']:
            raise HTTPException(409, '实验结果指纹不一致')
        data = json.loads(result.read_text('utf-8'))
        if data.get('complete') is False:
            raise HTTPException(409, '实验结果尚未完整')
        verified = bool(proof and proof.get('result_hashes', {}).get(name) == record['results_sha256'])
        output[name] = {'version': folder.name, 'summary': data['summary'], 'n': data.get('n'),
                        'conditions': data.get('domains'), 'paired': data.get('graph_relative_to_text'),
                        'verified': verified, 'verified_at': proof['at'] if verified else None}
        if name == 'course_bridge_validation':
            replay_path = folder / 'rule-replay.json'
            if replay_path.is_file():
                replay = json.loads(replay_path.read_text('utf-8'))
                if verified and (digest(replay_path) != proof.get('rule_replay_sha256')
                                 or replay.get('model_results_sha256') != record['results_sha256']):
                    raise HTTPException(409, '规则回放指纹不一致')
                if verified:
                    output[name]['rules'] = replay['summary']
    return output


def followup_router(root):
    router = APIRouter(prefix='/api/research')

    @router.get('/course-followup')
    def status():
        return followup_snapshot(root)

    return router
