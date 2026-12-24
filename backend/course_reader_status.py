"""Read-only course reader regression and source-bound answer comparisons."""
import json
from pathlib import Path

from backend.course_explanation import EXPLANATION_POLICY, IMPLEMENTATION_ID
from backend.parsing import digest
from backend.teaching_provider import reader_profile


def reader_snapshot(root, cohort='development', question=None):
    base = Path(root) / 'data/acceptance/course-reader-upgrade'
    studies = {}
    selected = None
    profile = reader_profile(root)
    for key in ('development', 'extension'):
        folder = base / (key + ('-deepseek' if profile['provider'] == 'deepseek' else '-published'))
        path = folder / 'results.json'
        if not path.exists():
            studies[key] = {'state': 'unavailable'}
            continue
        value = json.loads(path.read_text('utf-8'))
        proof = folder / 'verification.json'
        verified = False
        if proof.exists():
            check = json.loads(proof.read_text('utf-8'))
            if check['results_sha256'] != digest(path):
                raise ValueError('课程问答回归结果的校验指纹不一致。')
            verified = (check.get('complete') is True and value.get('complete') is True
                        and value.get('completed') == value.get('questions'))
        review_path = folder / 'semantic-review.json'
        review = json.loads(review_path.read_text('utf-8')) if review_path.exists() else None
        if review and review['results_sha256'] != digest(path):
            raise ValueError('逐题复查与实验结果版本不一致。')
        rows = value.pop('rows')
        studies[key] = {**value, 'state': 'complete' if verified else 'running',
                        'verified': verified, 'semantic_review': review}
        if key == cohort:
            cases = [{'id': row['id'], 'question': row['question'], 'kind': row['kind']} for row in rows]
            item = next((row for row in rows if row['id'] == question), None) if question else next(iter(rows), None)
            selected = {'cases': cases, 'case': item}
    graph_path = Path(root) / 'data/acceptance/course-explanation-v9/graph-retrieval-pilot.json'
    graph = json.loads(graph_path.read_text('utf-8')) if graph_path.exists() else None
    if graph:
        graph = {key: graph[key] for key in ('questions', 'results', 'scope', 'generation_requests', 'graph_id')}
    return {'studies': studies, 'selected': selected, 'graph_retrieval': graph,
            'production': {'policy': EXPLANATION_POLICY, 'implementation_id': IMPLEMENTATION_ID, **profile},
            'interpretation': '代理检查覆盖引用身份、片段定位和关键词。语义质量以另列的逐题复查为准。'}
