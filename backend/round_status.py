"""Read-only round progress and frozen Silver catalog, never starts inference."""
import json
import re
from hashlib import sha256
from pathlib import Path
from collections import Counter

from fastapi import APIRouter, HTTPException
from backend.parsing import digest
from research.paper_protocol import content_hash


def rounds_router(root):
    root = Path(root)
    router = APIRouter(prefix='/api/course-rounds')

    def read(path):
        return json.loads(path.read_text('utf-8')) if path.exists() else {}

    def parent():
        ident = read(root / 'research/course_rounds/pointer.json').get('id')
        if not isinstance(ident, str) or not re.fullmatch('[a-f0-9]{24}', ident):
            raise HTTPException(404, '本阶段尚未准备')
        return root / 'research/course_rounds' / ident

    def latest_release():
        expansion = root / 'research/course_benchmark_expansion'
        ident = read(expansion / 'pointer.json').get('id')
        if not isinstance(ident, str) or not re.fullmatch('[a-f0-9]{24}', ident):
            return None
        pointer = read(expansion / ident / 'extension-pointer.json')
        version = pointer.get('id')
        if not isinstance(version, str) or not re.fullmatch('[a-f0-9]{24}', version):
            return None
        folder = expansion / ident / 'extension' / version
        try:
            raw = (folder / 'manifest.json').read_bytes()
        except FileNotFoundError:
            return None
        if sha256(raw).hexdigest() != pointer.get('manifest_sha256'):
            raise HTTPException(409, '课程扩展题集清单校验失败')
        manifest = json.loads(raw)
        if manifest.get('id') != version:
            raise HTTPException(409, '课程扩展题集版本不一致')
        return folder, manifest

    def added_practice():
        base = root / 'research/course_confirmation_v2'
        pointer = read(base / 'active.json')
        version = Path(pointer.get('folder', '')).name
        if not re.fullmatch('[a-f0-9]{24}', version):
            return []
        folder = base / version
        manifest = read(folder / 'cohort-manifest.json')
        if not manifest:
            return []
        path = folder / 'cohort.json'
        if not path.is_file() or digest(path) != manifest.get('sha256'):
            raise HTTPException(409, '新增练习题指纹不一致')
        rows = read(path)['practice']
        if len(rows) != manifest['counts']['practice']:
            raise HTTPException(409, '新增练习题数量不一致')
        supplement = read(folder / 'practice-supplement-manifest.json')
        if supplement:
            extra = folder / 'practice-supplement.json'
            if (supplement.get('cohort_sha256') != manifest['sha256'] or not extra.is_file()
                    or digest(extra) != supplement.get('sha256')):
                raise HTTPException(409, '补充练习题指纹不一致')
            extra_rows = read(extra)
            if len(extra_rows) != supplement.get('n'):
                raise HTTPException(409, '补充练习题数量不一致')
            rows += extra_rows
        return [{'id': r['id'], 'question': r['question'], 'answer': r['answer'], 'type': 'source_short_answer',
                 'sources': {'P1': r['source']}, 'points': [{'source': 'P1', 'claim': r['answer']}],
                 'review_route': r.get('review_route', 'local_model_critic_and_ocr_span_match'),
                 'human_gold': False} for r in rows]

    def combined_dataset(release):
        folder, manifest = release
        name = 'expanded-course-silver.json'
        try:
            raw = (folder / name).read_bytes()
        except FileNotFoundError:
            raise HTTPException(409, '课程扩展题集文件缺失') from None
        if sha256(raw).hexdigest() != manifest.get('files_sha256', {}).get(name):
            raise HTTPException(409, '课程扩展题集内容校验失败')
        extra = added_practice()
        questions = [*json.loads(raw), *extra]
        if len({r['id'] for r in questions}) != len(questions):
            raise HTTPException(409, '组合题库含重复编号')
        if extra:
            components = [{'kind': 'base', 'id': manifest['id'], 'manifest_sha256': content_hash(manifest)},
                          {'kind': 'added_practice', 'n': len(extra), 'content_sha256': content_hash(extra)}]
            combined = {**manifest, 'id': content_hash(components)[:24], 'n': len(questions),
                        'all_types': dict(Counter(r['type'] for r in questions)),
                        'components': components, 'content_sha256': content_hash(questions),
                        'base_manifest': manifest, 'kind': 'composite_course_catalog'}
        else:
            combined = manifest
        return {'manifest': combined, 'added_practice_count': len(extra), 'questions': questions}

    @router.get('/status')
    def status():
        p = parent()
        catalog_id = read(p / 'catalog-pointer.json').get('id')
        study_id = read(p / 'study-pointer.json').get('id')
        role_id = read(p / 'role-confirmation-pointer.json').get('id')
        for ident in (catalog_id, study_id, role_id):
            if ident is not None and not re.fullmatch('[a-f0-9]{24}', ident):
                raise HTTPException(409, '阶段版本无效')
        study = p / 'study' / (study_id or '_')
        result = read(study / 'results.json')
        role = read(p / 'role_confirmation' / (role_id or '_') / 'results.json')
        latest = latest_release()
        latest_catalog = None
        if latest:
            manifest = combined_dataset(latest)['manifest']
            latest_catalog = {k: manifest[k] for k in ('id', 'n', 'holdout', 'all_types')}
        return {'id': p.name, 'pipeline': read(p / 'pipeline.json'),
                'catalog': read(p / 'catalog' / (catalog_id or '_') / 'manifest.json'),
                'latest_catalog': latest_catalog,
                'comparison': {k: result.get(k) for k in ('summaries', 'comparisons', 'usage')},
                'performance': read(study / 'http-results.json').get('timings'),
                'refusals': read(study / 'refusal-results.json'),
                'role': {k: role.get(k) for k in ('n', 'passes_gate', 'summaries', 'order_value_changes', 'missing_evidence_non_abstentions')},
                'paid_api_requests': 0}

    @router.get('/dataset')
    def dataset():
        p = parent()
        ident = read(p / 'catalog-pointer.json').get('id', '')
        if not re.fullmatch('[a-f0-9]{24}', ident):
            raise HTTPException(404, '题集尚未冻结')
        folder = p / 'catalog' / ident
        manifest = read(folder / 'manifest.json')
        if digest(folder / 'dataset.json') != manifest['dataset_sha256']:
            raise HTTPException(409, '题集哈希不一致')
        return {'manifest': manifest, 'questions': read(folder / 'dataset.json')}

    @router.get('/dataset/latest')
    def latest_dataset():
        release = latest_release()
        if not release:
            raise HTTPException(404, '课程扩展题集尚未冻结')
        return combined_dataset(release)

    return router
