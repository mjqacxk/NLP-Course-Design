import zipfile

import pytest

from research.secondary_benchmark_resources import archive_members


def test_official_release_audit_lists_members_without_parsing_question_or_gold(tmp_path):
    path = tmp_path / 'release.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('dev.json', '[FIXTURE] intentionally not valid JSON; never parse rows at acquisition')
        archive.writestr('id_aliases.json', '[FIXTURE] aliases')
    assert {row['name'] for row in archive_members(path)} == {'dev.json', 'id_aliases.json'}


def test_external_release_requires_aliases_before_evaluation(tmp_path):
    path = tmp_path / 'old.zip'
    with zipfile.ZipFile(path, 'w') as archive:
        archive.writestr('dev.json', '[FIXTURE]')
    with pytest.raises(ValueError, match='lacks development data or aliases'):
        archive_members(path)
