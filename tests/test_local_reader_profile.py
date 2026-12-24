from research.local_reader_profile import profile
from research.chronology_study import STRONG_SYSTEM
from research.paper_protocol import content_hash
from research.hotpot_model_pilot import write_json


def test_reader_profile_stays_original_without_completed_verification(tmp_path):
    assert profile(tmp_path)['promoted_after_independent_confirmation'] is False
    assert not (tmp_path / 'data').exists()


def test_reader_profile_requires_all_confirmation_tasks_and_matching_prompt(tmp_path):
    ident = 'f' * 24
    folder = tmp_path / 'data/reader_confirmations' / ident
    write_json(tmp_path / 'research/reader_confirmation/protocol.json', {'id': ident, 'spec': {'candidate_system_sha256': content_hash(STRONG_SYSTEM)}})
    write_json(folder / 'summary.json', {'complete': True, 'criterion_met': True, 'planned_tasks': 200})
    assert profile(tmp_path)['promoted_after_independent_confirmation'] is False
    write_json(folder / 'verification.json', {'method_outcomes_verified': 200, 'same_retrieved_evidence_and_generator_settings': True})
    assert profile(tmp_path)['promoted_after_independent_confirmation'] is True
    write_json(folder / 'verification.json', {'method_outcomes_verified': 198, 'same_retrieved_evidence_and_generator_settings': True})
    assert profile(tmp_path)['promoted_after_independent_confirmation'] is False
