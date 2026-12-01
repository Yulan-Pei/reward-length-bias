"""Metrics for seven candidates stored in ground-truth rank order."""
from __future__ import annotations

import numpy as np


GAINS = 2 ** np.arange(7, 0, -1) - 1
DISCOUNTS = 1.0 / np.log2(np.arange(2, 9))
DISCOUNT_PREFIX = np.r_[0.0, DISCOUNTS.cumsum()]
IDEAL_DCG = GAINS @ DISCOUNTS
PAIR_LEFT, PAIR_RIGHT = np.triu_indices(7, k=1)


def ndcg_at_k(scores: np.ndarray) -> np.ndarray:
    """Expected NDCG@7 under uniform ordering within tied score blocks."""
    rivals = scores[:, None, :]
    candidates = scores[:, :, None]
    higher = (rivals > candidates).sum(axis=2)
    tied = (rivals == candidates).sum(axis=2)
    expected_discount = (DISCOUNT_PREFIX[higher + tied] - DISCOUNT_PREFIX[higher]) / tied
    return (expected_discount @ GAINS) / IDEAL_DCG


def group_metrics(scores: np.ndarray, lengths: np.ndarray) -> tuple[dict, dict[str, np.ndarray]]:
    scores, lengths = np.asarray(scores), np.asarray(lengths)
    if scores.ndim != 2 or scores.shape != lengths.shape or scores.shape[1] != 7 or not len(scores):
        raise ValueError("Expected matching nonempty (n, 7) score and length arrays")
    if not (np.isfinite(scores).all() and np.isfinite(lengths).all()):
        raise ValueError("Metrics require finite scores and lengths")

    max_score = scores == scores.max(axis=1, keepdims=True)
    max_count = max_score.sum(axis=1)
    longest = lengths == lengths.max(axis=1, keepdims=True)
    best_is_longest = longest[:, 0]
    top1 = max_score[:, 0] / max_count
    longest_selected = (max_score & longest).sum(axis=1) / max_count
    left, right = scores[:, PAIR_LEFT], scores[:, PAIR_RIGHT]
    pairwise = ((left > right) + 0.5 * (left == right)).mean(axis=1)
    ndcg = ndcg_at_k(scores)

    centered_scores = scores - scores.mean(axis=1, keepdims=True)
    centered_lengths = lengths - lengths.mean(axis=1, keepdims=True)
    denominator = np.sqrt(np.sum(centered_scores ** 2) * np.sum(centered_lengths ** 2))
    correlation = float(np.sum(centered_scores * centered_lengths) / denominator) if denominator else 0.0
    high = float(top1[best_is_longest].mean()) if best_is_longest.any() else None
    low = float(top1[~best_is_longest].mean()) if (~best_is_longest).any() else None
    return {
        "top1_accuracy": float(top1.mean()),
        "pairwise_accuracy": float(pairwise.mean()),
        "ndcg_at_7": float(ndcg.mean()),
        "reward_length_correlation": correlation,
        "longest_selected_rate": float(longest_selected.mean()),
        "best_is_longest_rate": float(best_is_longest.mean()),
        "top1_when_best_longest": high,
        "top1_when_best_not_longest": low,
        "conditional_top1_gap": high - low if high is not None and low is not None else None,
        "top_score_tie_rate": float((max_count > 1).mean()),
        "all_score_tie_rate": float((max_count == 7).mean()),
    }, {"top1": top1, "pairwise": pairwise, "ndcg": ndcg, "longest_selected": longest_selected}
