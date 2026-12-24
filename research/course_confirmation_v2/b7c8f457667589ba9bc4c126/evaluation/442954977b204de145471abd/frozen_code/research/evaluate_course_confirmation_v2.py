"""Paired local evaluation on the frozen cohort. References are only used for scoring."""

import asyncio
import json
import re
import statistics
from collections import Counter

from backend.answer_release import ReleasedCourseAnswerService
from backend.course_parts import CoursePartsAnswerService, merge_parts, question_parts
from research.bc_reader_study import FrozenText
from research.course_confirmation_v2 import BASE, CAPS, compact, key, read_json, setup
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock


def score(result, refs):
    if 'error' in result:
        return {'all_in_context': False, 'all_cited': False, 'all_span_match': False, 'joint': False, 'error': True}
    cited, contexts = {key(s) for s in result['citations']}, {key(s) for s in result['evidence']}
    required = {key(row['source']) for row in refs}
    answer = compact(re.sub(r'\[SOURCE[^\]]+\]', '', result['answer']))
    matched = all(compact(row['answer']) in answer for row in refs)
    return {'all_in_context': required <= contexts, 'all_cited': required <= cited, 'all_span_match': matched,
            'joint': matched and required <= cited, 'error': False}


async def evaluate():
    release = ROOT / read_json(BASE / 'active.json')['folder']
    manifest = read_json(release / 'cohort-manifest.json')
    if manifest['sha256'] != sha256(release / 'cohort.json'):
        raise ValueError('Cohort file changed after the freeze')
    cohort = read_json(release / 'cohort.json')
    index, historical, _ = setup()
    if index.id != read_json(release / 'protocol.json')['spec']['index']:
        raise ValueError('Text index changed')
    assert len(cohort['single']) == 60 and len(cohort['cross']) == 40 and len(cohort['scope_refusal']) == 20
    assert all(key(r['source']) not in historical for r in cohort['single'])
    spec = {'cohort': manifest['sha256'], 'index': index.id, 'code': {p: sha256(ROOT / p) for p in (
        'backend/course_answer.py', 'backend/answer_release.py', 'backend/course_parts.py',
        'research/evaluate_course_confirmation_v2.py')}, 'methods': ['production', 'explicit_split'],
        'questions_only': True, 'score': 'normalized reference-span match AND frozen physical page cited',
        'cross_parts_share_single_questions': True, 'caps': CAPS}
    folder = release / 'evaluation' / content_hash(spec)[:24]
    folder.mkdir(parents=True, exist_ok=True)
    with run_lock(folder):
        if not (folder / 'protocol.json').exists():
            write_json(folder / 'protocol.json', {'spec': spec, 'frozen_at': now()})
        queries = [r['question'] for name in ('single', 'cross', 'scope_refusal') for r in cohort[name]]
        client = LocalModelSession(folder / 'embedding', caps=CAPS)
        vector_path = folder / 'vectors.json'
        if not vector_path.exists():
            write_json(vector_path, [vector.tolist() for vector in client.embed_sync(queries)])
        text = FrozenText(index, dict(zip(queries, read_json(vector_path), strict=True)))
        baseline = ReleasedCourseAnswerService(folder, text, caps=CAPS)
        candidate = CoursePartsAnswerService(folder, text, caps=CAPS)
        single_answers, scores = {}, []
        for group in ('single', 'cross', 'scope_refusal'):
            for row in cohort[group]:
                ident, question = row['id'], row['question']
                path = folder / 'answers' / (ident + '.json')
                if path.exists():
                    result = read_json(path)
                else:
                    try:
                        result = await baseline.query(question, workspace=folder / 'reader')
                    except (ValueError, RuntimeError, OSError) as error:
                        result = {'error': str(error)}
                    write_json(path, result)
                if group == 'single':
                    single_answers[ident] = result
                    scores.append({'id': ident, 'group': group, 'production': score(result, [row])})
                elif group == 'cross':
                    assert question_parts(question) == tuple(p['question'] for p in row['parts'])
                    parts = [single_answers[p['id']] for p in row['parts']]
                    split = merge_parts(parts) if all('error' not in p for p in parts) else {'error': 'Part failed'}
                    candidate_score = score(split, row['parts'])
                    if 'error' not in split:
                        part_scores = [score(r, [p]) for r, p in zip(parts, row['parts'], strict=True)]
                        candidate_score['partwise_joint'] = all(s['joint'] for s in part_scores)
                    write_json(folder / 'split' / (ident + '.json'), split)
                    scores.append({'id': ident, 'group': group, 'production': score(result, row['parts']),
                                   'explicit_split': candidate_score})
                else:
                    refused = await candidate.query(question, workspace=folder / 'reader')
                    write_json(folder / 'split' / (ident + '.json'), refused)
                    def clean_refusal(r):
                        return 'error' not in r and not r['citations'] and '证据不足' in r['answer']
                    scores.append({'id': ident, 'group': group, 'production': {'refused': clean_refusal(result)},
                                   'explicit_split': {'refused': clean_refusal(refused)}})
                print(group, ident, flush=True)
        summary = {}
        for group in ('single', 'cross', 'scope_refusal'):
            selected = [r for r in scores if r['group'] == group]
            summary[group] = {'n': len(selected)}
            for method in ('production', 'explicit_split'):
                rows = [r[method] for r in selected if method in r]
                if rows:
                    summary[group][method] = dict(Counter(k for r in rows for k, v in r.items() if v))
        cross = [r for r in scores if r['group'] == 'cross']
        paired = Counter(r['explicit_split']['joint'] - r['production']['joint'] for r in cross)
        times = {}
        for name in ('answers', 'split'):
            results = [read_json(folder / name / (r['id'] + '.json')) for r in cross]
            durations = [r['timings']['total_s'] for r in results if 'error' not in r]
            times[name] = {'n': len(durations), 'median_s': statistics.median(durations) if durations else None}
        write_json(folder / 'results.json', {'summary': summary, 'cross_joint_paired': {
            'wins': paired[1], 'ties': paired[0], 'losses': paired[-1]}, 'scores': scores, 'cross_timings': times,
            'timing_note': 'Split totals sum the existing standalone part timings; not a live concurrent latency test',
            'embedding_usage': client.stats(), 'reader_usage': LocalModelSession(folder / 'reader/inference', caps=CAPS).stats(),
            'repair_ledger': 'data/release_citation_repair', 'completed_at': now()})
        write_json(BASE / 'evaluation-active.json', {'folder': folder.relative_to(ROOT).as_posix(),
                   'results_sha256': sha256(folder / 'results.json')})
        print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    asyncio.run(evaluate())
