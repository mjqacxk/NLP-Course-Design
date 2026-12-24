import json
import sqlite3
from collections import Counter

import pytest
import tiktoken

from research import course_sources as course
from research.reproduction_io import write_json


def fixture_page(doc, page):
    return {'document_id': doc, 'page': page,
            'text': ('[FIXTURE] 这是一段用于离线测试的课程原文，讨论语言模型如何根据上下文预测词语。\n' * 5)}


def test_course_sampling_preserves_fixed_coverage_and_has_no_old_or_withheld_page_overlap():
    docs = [{'id': f'fixture-doc-{i}', 'name': '[FIXTURE] lecture', 'page_count': 12} for i in range(12)]
    pages = [fixture_page(d['id'], p) for d in docs for p in range(1, 13)]
    blocked = {(d['id'], 1) for d in docs}
    positive, withheld = course.choose_pages(docs, pages, blocked)
    assert len(positive) == 72 and len(withheld) == 20
    assert set(Counter(r['document_id'] for r in positive).values()) == {6}
    def keys(values):
        return {(r['document_id'], r['page']) for r in values}
    assert not keys(positive) & blocked and not keys(withheld) & blocked
    assert not keys(positive) & keys(withheld)
    reversed_positive, reversed_withheld = course.choose_pages(list(reversed(docs)), list(reversed(pages)), blocked)
    assert positive == reversed_positive and withheld == reversed_withheld


def test_course_source_shortage_does_not_silently_lower_the_per_lecture_quota():
    docs = [{'id': 'fixture', 'name': '[FIXTURE] lecture', 'page_count': 5}]
    with pytest.raises(ValueError, match='sampling quotas remain fixed'):
        course.choose_pages(docs, [fixture_page('fixture', p) for p in range(1, 6)], set())


def test_textual_eligibility_rejects_short_corrupt_or_overlong_ocr():
    encoder = tiktoken.get_encoding('cl100k_base')
    assert course.eligible(fixture_page('fixture', 1)['text'], encoder)
    assert not course.eligible('[FIXTURE] q=k*v', encoder)
    assert not course.eligible(('这是原文\ufffd\ufffd\ufffd' * 40), encoder)
    assert not course.eligible(fixture_page('fixture', 1)['text'] * 20, encoder)


def test_history_excludes_all_candidate_pages_and_keeps_old_question_identity(tmp_path):
    name = course.EXPOSURE_FILES[0]
    path = tmp_path / name
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'question': '[FIXTURE] A prior course question?',
        'gold_evidence': [{'document_id': 'fixture-a', 'page': 2}],
        'candidate_evidence': [{'document_id': 'fixture-b', 'page_start': 4, 'page_end': 6}]}) + '\n', encoding='utf-8')
    blocked, questions, files = course.historical_exposure(tmp_path)
    assert blocked == {('fixture-a', 2), ('fixture-b', 4), ('fixture-b', 5), ('fixture-b', 6)}
    assert questions == ['[FIXTURE] A prior course question?'] and name in files


def test_cross_chapter_and_multihop_slots_need_different_lectures_and_are_not_approved_questions():
    sources = [{'id': f'fixture-{d}-{p}', 'document_id': f'fixture-doc-{d}'} for d in range(2) for p in range(6)]
    slots = course.draft_slots(sources, per_type=3)
    lookup = {r['id']: r for r in sources}
    assert Counter(r['category'] for r in slots) == dict.fromkeys(course.TYPES, 3)
    for row in slots:
        assert 'question' not in row and row['category_requires_dual_review']
        if row['category'] in ('cross_chapter', 'multi_hop'):
            assert len({lookup[key]['document_id'] for key in row['source_ids']}) == 2


def test_different_course_inventory_stops_before_a_new_source_plan_is_written(tmp_path):
    data = tmp_path / 'data'
    data.mkdir()
    with sqlite3.connect(data / 'catalog.sqlite') as db:
        db.executescript('''CREATE TABLE documents(id TEXT,name TEXT,path TEXT,sha256 TEXT,page_count INT,removed INT,format TEXT);
          CREATE TABLE pages(document_id TEXT,page INT,title TEXT,text TEXT);
          CREATE TABLE chunk_sources(index_id TEXT,document_id TEXT,page_start INT);''')
    with pytest.raises(ValueError, match='original12-PDF891-page'):
        course.prepare(tmp_path)
    assert not (data / 'reproduction_local').exists()


def test_missing_renderer_is_not_reported_as_a_completed_visual_review(tmp_path, monkeypatch):
    monkeypatch.setattr(course, 'prepare', lambda *args: (tmp_path, {}))
    monkeypatch.setattr(course.shutil, 'which', lambda *args: None)
    with pytest.raises(ValueError, match='Poppler pdftoppm is required'):
        course.render(tmp_path)
    assert not (tmp_path / 'previews').exists()


def test_changed_page_preview_is_never_silently_reused(tmp_path, monkeypatch):
    write_json(tmp_path / 'sources.json', [{'id': 'fixture-source'}])
    write_json(tmp_path / 'withheld_sources.json', [])
    preview = tmp_path / 'previews/fixture-source.png'
    preview.parent.mkdir()
    preview.write_bytes(b'[FIXTURE] not a real image')
    write_json(preview.with_suffix('.json'), {'image_sha256': 'fixture-original-hash'})
    monkeypatch.setattr(course, 'prepare', lambda *args: (tmp_path, {}))
    monkeypatch.setattr(course.shutil, 'which', lambda *args: 'fixture-renderer-never-invoked')
    with pytest.raises(ValueError, match='page preview changed'):
        course.render(tmp_path)
