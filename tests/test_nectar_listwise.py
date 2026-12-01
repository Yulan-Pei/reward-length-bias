import numpy as np
import torch

from nectar_listwise_experiment import (
    centered_correlation,
    load_or_encode,
    group_metrics,
    hierarchical_paired_bootstrap_comparison,
    paired_bootstrap_comparison,
    preference_loss,
)


def test_two_candidate_pl_equals_bradley_terry():
    scores = torch.tensor([[2.0, -1.0], [0.2, 0.1]])
    assert torch.allclose(preference_loss(scores, "pairwise_bt"), preference_loss(scores, "top1_pl"))
    assert torch.allclose(preference_loss(scores, "pairwise_bt"), preference_loss(scores, "full_pl"))


def test_all_losses_prefer_correct_ordering():
    correct = torch.tensor([[3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0]])
    reversed_scores = torch.flip(correct, dims=[1])
    for kind in ("pairwise_bt", "top1_pl", "full_pl"):
        assert preference_loss(correct, kind) < preference_loss(reversed_scores, kind)


def test_centered_correlation_ignores_group_offsets():
    lengths = torch.tensor([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0]])
    scores = lengths + torch.tensor([[100.0], [-50.0]])
    assert torch.isclose(centered_correlation(scores, lengths), torch.tensor(1.0))


def test_perfect_ranking_metrics_are_one():
    scores = np.tile(np.arange(7, 0, -1, dtype=np.float32), (3, 1))
    lengths = np.tile(np.array([3, 7, 2, 6, 1, 5, 4], dtype=np.float32), (3, 1))
    metrics, _ = group_metrics(scores, lengths)
    assert metrics["top1_accuracy"] == 1.0
    assert metrics["pairwise_accuracy"] == 1.0
    assert np.isclose(metrics["ndcg_at_7"], 1.0)


def test_uniform_score_ties_use_expected_rank_and_include_all_longest_candidates():
    scores = np.zeros((1, 7))
    lengths = np.array([[8, 1, 8, 3, 4, 5, 6]])
    result, _ = group_metrics(scores, lengths)
    gains = 2 ** np.arange(7, 0, -1) - 1
    discounts = 1 / np.log2(np.arange(2, 9))
    assert result["top1_accuracy"] == 1 / 7
    assert result["pairwise_accuracy"] == 0.5
    assert np.isclose(result["ndcg_at_7"], gains.mean() * discounts.sum() / (gains @ discounts))
    assert result["longest_selected_rate"] == 2 / 7
    assert result["best_is_longest_rate"] == 1
    assert result["all_score_tie_rate"] == 1


def test_partial_ties_do_not_receive_ground_truth_ordering():
    scores = np.array([[7, 7, 5, 4, 3, 2, 1]])
    lengths = np.array([[2, 2, 1, 1, 1, 1, 1]])
    tied, _ = group_metrics(scores, lengths)
    first, _ = group_metrics(np.array([[8, 7, 5, 4, 3, 2, 1]]), lengths)
    second, _ = group_metrics(np.array([[7, 8, 5, 4, 3, 2, 1]]), lengths)
    assert tied["top1_accuracy"] == 0.5
    assert np.isclose(tied["ndcg_at_7"], (first["ndcg_at_7"] + second["ndcg_at_7"]) / 2)


def test_embedding_cache_invalidates_on_changed_input_and_model_revision(tmp_path):
    calls = []

    class Encoder:
        def encode(self, texts, **kwargs):
            calls.extend(texts)
            return np.ones((len(texts), 2))

    answers = [{"rank": rank, "answer": f"answer {rank}"} for rank in range(1, 8)]
    original = {"train": [{"prompt": "first", "answers": answers}]}
    changed = {"train": [{"prompt": "other", "answers": answers}]}
    cache = tmp_path / "encoder.npz"
    load_or_encode(Encoder, original, cache, 8, "encoder", "v1")
    load_or_encode(Encoder, original, cache, 8, "encoder", "v1")
    assert len(calls) == 7
    load_or_encode(Encoder, changed, cache, 8, "encoder", "v1")
    assert len(calls) == 14 and calls[-1].startswith("other\n")
    load_or_encode(Encoder, changed, cache, 8, "encoder", "v2")
    assert len(calls) == 21


def test_paired_bootstrap_reports_second_minus_first():
    first = np.tile(np.arange(7, 0, -1, dtype=np.float32), (20, 1))
    second = np.flip(first, axis=1).copy()
    lengths = np.tile(np.array([3, 7, 2, 6, 1, 5, 4], dtype=np.float32), (20, 1))
    result = paired_bootstrap_comparison(first, second, lengths, repetitions=100)
    assert result["direction"] == "second_minus_first"
    assert result["delta"]["top1_accuracy"]["estimate"] == -1.0
    assert result["delta"]["ndcg_at_7"]["ci_95"][1] < 0

    hierarchical = hierarchical_paired_bootstrap_comparison(
        [first, first], [second, second], lengths, repetitions=100
    )
    assert hierarchical["resampling_units"] == ["optimization_seed", "prompt"]
    assert hierarchical["delta"]["top1_accuracy"]["estimate"] == -1.0
