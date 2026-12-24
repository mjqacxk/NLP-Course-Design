import json

import pytest

from backend.reviewed_course import ReviewedCourseDemo


def test_reviewed_index_cannot_escape_its_directory(tmp_path):
    base = tmp_path / 'data/course_design'
    base.mkdir(parents=True)
    (base / 'reviewed-active.json').write_text(json.dumps({'folder':'../../outside','release_id':'x'}))
    with pytest.raises(ValueError, match='路径无效'):
        ReviewedCourseDemo(tmp_path, enabled=True).serving_folder()


@pytest.mark.asyncio
async def test_disabled_graph_does_not_load_index(tmp_path):
    service = ReviewedCourseDemo(tmp_path, enabled=False)
    assert service.status()['enabled'] is False
    with pytest.raises(ValueError, match='未启用'):
        await service.get()
