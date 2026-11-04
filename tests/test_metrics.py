import pytest

from research.metrics import answer_metrics, retrieval_metrics
from research.run_experiments import load_dataset, summarize


def test_retrieval_deduplicates_ranked_pages():
    result = retrieval_metrics(["a", "a", "x", "b"], ["a", "b"], k=3)
    assert result["recall_at_k"] == 1
    assert result["precision_at_k"] == 2/3
    assert result["mrr_at_k"] == 1
    assert 0 < result["ndcg_at_k"] < 1
    assert all(v is None for v in retrieval_metrics([], []).values())


def test_answer_f1_and_missing_are_distinct():
    assert answer_metrics("隐马尔可夫。", "隐马尔可夫")["exact_match"] == 1
    assert answer_metrics("HMM CRF", "HMM")["token_f1"] == 2/3
    assert answer_metrics("HMM", "")["exact_match"] is None


def test_pending_dataset_cannot_be_evaluated(tmp_path):
    path = tmp_path / "unreviewed.jsonl"
    path.write_text('{"id":"q1","question":"question","review_status":"pending"}\n', "utf-8")
    with pytest.raises(ValueError, match="人工审核"):
        load_dataset(path)


def test_summary_keeps_missing_cost_and_failed_runs():
    report = summarize([{"mode": "naive", "status": "success", "elapsed_s": 1.2},
                        {"mode": "naive", "status": "error", "elapsed_s": .3}])
    assert report["naive"]["estimated_cost"] is None
    assert report["naive"]["n_failed"] == 1
