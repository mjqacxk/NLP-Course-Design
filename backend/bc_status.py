"""Read-only summaries for the B+C review; partial runs stay visibly partial."""
import json
from pathlib import Path

from fastapi import APIRouter, HTTPException


def bc_snapshot(root):
    base = (Path(root) / 'research/bc_round').resolve()

    def read(path):
        return json.loads(path.read_text('utf-8')) if path.is_file() else None

    output = {'human_gold': False, 'candidate_promoted': False}
    for name, pointer, result in [('audit', 'audit', 'summary.json'),
                                  ('packing', 'packing', 'results.json'),
                                  ('reader', 'reader', 'results.json')]:
        record = read(base / (pointer + '-pointer.json'))
        if not record:
            output[name] = {'state': 'pending'}
            continue
        relative = record.get('folder')
        if not isinstance(relative, str):
            raise HTTPException(409, '审核版本路径无效')
        folder = (Path(root) / relative).resolve()
        if not folder.is_relative_to(base) or folder == base:
            raise HTTPException(409, '审核版本路径超出范围')
        data = read(folder / result)
        verified = read(folder / 'verification.json')
        issues = []
        if verified:
            if not isinstance(data, dict):
                issues.append('校验记录存在但结果文件缺失')
            else:
                if any(verified.get(key) != value for key, value in data.items()):
                    issues.append('结果与校验记录不一致')
                n = data.get('questions', 0)
                if not isinstance(n, int) or n <= 0:
                    issues.append('题目总数无效')
                elif name == 'audit':
                    if data.get('reviewed') != n or data.get('literal_failure_ids'):
                        issues.append('审核覆盖不完整或原文检查失败')
                else:
                    expected = ({'naive','hybrid','original_first','original_only','reserved_2000'}
                                if name == 'packing' else {'bge','production','facet_current','facet_split'})
                    completed = data.get('completed', {})
                    if set(completed) != expected or any(count != n for count in completed.values()):
                        issues.append('方法任务未全部完成')
        output[name] = {'state': ('invalid' if issues else 'finished') if verified else 'running',
                        'integrity_issues': issues,
                        'version': folder.name, 'result': data,
                        'verification': verified}
        if name == 'reader':
            output[name]['spot_review'] = read(folder / 'agent-case-review.json')
    return output


def bc_router(root):
    router = APIRouter(prefix='/api/research')

    @router.get('/bc-review')
    def status():
        return bc_snapshot(root)

    return router
