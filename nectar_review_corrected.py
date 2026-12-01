"""Re-score archived Nectar predictions with expected metrics under score ties."""
import argparse
import io
import json
import math
import re
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from nectar_metrics import ndcg_at_k


def row_mean(values, mask):
    return float(values[mask].mean()) if mask.any() else None


def metrics(scores, lengths):
    scores, lengths = np.asarray(scores, dtype=np.float64), np.asarray(lengths, dtype=np.float64)
    if scores.ndim != 2 or scores.shape != lengths.shape or scores.shape[1] != 7:
        raise ValueError("Expected matched (n, 7) score and length arrays")
    if not (np.isfinite(scores).all() and np.isfinite(lengths).all()):
        raise ValueError("Metrics require finite inputs")
    maxima = scores == scores.max(axis=1, keepdims=True)
    top1 = maxima[:, 0] / maxima.sum(axis=1)
    longest = lengths == lengths.max(axis=1, keepdims=True)
    selected = (maxima & longest).sum(axis=1) / maxima.sum(axis=1)
    best_longest = longest[:, 0]

    i, j = np.triu_indices(7, 1)
    margins = scores[:, i] - scores[:, j]
    pairwise = (margins > 0).mean(axis=1) + 0.5 * (margins == 0).mean(axis=1)
    ndcg = ndcg_at_k(scores)

    x = scores - scores.mean(1, keepdims=True)
    y = lengths - lengths.mean(1, keepdims=True)
    score_zero = np.ptp(scores, axis=1) == 0
    length_zero = np.ptp(lengths, axis=1) == 0
    valid = ~(score_zero | length_zero)
    numer = (x * y).sum(axis=1)
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    row_r = np.divide(numer, denom, out=np.zeros(len(scores)), where=valid)
    pooled_den = np.linalg.norm(x) * np.linalg.norm(y)
    high, low = row_mean(top1, best_longest), row_mean(top1, ~best_longest)
    summary = {
        "n": len(scores), "top1_expected": float(top1.mean()), "ndcg_expected": float(ndcg.mean()),
        "pairwise_half_ties": float(pairwise.mean()),
        "top1_argmax_old": float((scores.argmax(1) == 0).mean()),
        "longest_selected_expected": float(selected.mean()), "best_is_longest_n": int(best_longest.sum()),
        "top1_when_best_longest": high, "top1_when_best_not_longest": low,
        "conditional_top1_gap": high - low if high is not None and low is not None else None,
        "top_score_tie_n": int((maxima.sum(axis=1) > 1).sum()),
        "any_score_tie_n": int((margins == 0).any(axis=1).sum()),
        "pairwise_tie_rate": float((margins == 0).mean()),
        "row_r_defined": row_mean(row_r, valid), "row_r_zero_fill": float(row_r.mean()),
        "zero_score_variance_n": int(score_zero.sum()), "zero_length_variance_n": int(length_zero.sum()),
        "undefined_row_r_n": int((~valid).sum()), "within_r": float(numer.sum() / pooled_den) if pooled_den else None,
    }
    return summary, {"row_r": row_r, "valid": valid, "top1_expected": top1, "ndcg_expected": ndcg,
                     "pairwise_half_ties": pairwise}


def read_pairs(archive):
    pattern = re.compile(r"(?:^|/)seed(\d+)/(pairwise_bt|top1_pl|full_pl)/(validation|test)_scores(?:_(\d+))?\.npz$")
    records = {}
    for item in archive.namelist():
        match = pattern.search(item)
        if not match:
            continue
        seed, loss, split, step = match.groups()
        key = (split, int(seed), int(step or 375), loss)
        if key in records:
            raise ValueError(f"Duplicate scores for {key}")
        with np.load(io.BytesIO(archive.read(item)), allow_pickle=False) as raw:
            records[key] = {k: raw[k] for k in ("scores", "lengths", "ids")}
    return records


def interval(delta, sample):
    out = np.empty(len(sample))
    for index, ids in enumerate(sample):
        out[index] = delta[ids].mean()
    return [float(v) for v in np.quantile(out, (0.025, 0.975))]


def sign_test(values):
    pos, neg = sum(v > 0 for v in values), sum(v < 0 for v in values)
    n = pos + neg
    lower_tail = sum(math.comb(n, i) for i in range(min(pos, neg) + 1))
    return {"positive": pos, "negative": neg, "n_nonzero": n,
            "p_two_sided": min(1.0, 2 * lower_tail / (2 ** n))}


def review(records):
    runs, details, paired = {}, {}, {}
    for key, entry in records.items():
        if len(entry["ids"]) != len(np.unique(entry["ids"])) or len(entry["ids"]) != len(entry["scores"]):
            raise ValueError(f"Invalid prompt IDs for {key}")
        runs["|".join(map(str, key))], details[key] = metrics(entry["scores"], entry["lengths"])
    for split, seed, step, loss in details:
        if loss != "pairwise_bt":
            continue
        left, right = (split, seed, step, loss), (split, seed, step, "full_pl")
        if right not in details:
            continue
        if not all(np.array_equal(records[left][key], records[right][key]) for key in ("ids", "lengths")):
            raise ValueError(f"Unmatched prompt IDs or lengths for {left} and {right}")
        a, b = details[left], details[right]
        joint = a["valid"] & b["valid"]
        deltas = {k: b[k] - a[k] for k in ("top1_expected", "ndcg_expected", "pairwise_half_ties", "row_r")}
        deltas["row_r_joint_defined"] = deltas["row_r"][joint]
        deltas["row_r_zero_fill"] = deltas.pop("row_r")
        rng = np.random.default_rng(42)
        pair = {"joint_defined_n": int(joint.sum())}
        for name, delta in deltas.items():
            if delta.size:
                sample = rng.integers(len(delta), size=(2000, len(delta)))
                pair[name] = {"delta": float(delta.mean()), "prompt_ci_95": interval(delta, sample)}
        paired[f"{split}|{seed}|{step}"] = pair
    block = {}
    for seed in sorted({key[1] for key in records}):
        pair = [paired.get(f"{split}|{seed}|375") for split in ("validation", "test")]
        if all(pair):
            block[str(seed)] = {metric: float(np.mean([p[metric]["delta"] for p in pair]))
                                for metric in pair[0] if metric != "joint_defined_n" and metric in pair[1]}
    return {
        "tie_policy": "Uniform score tie ordering; any candidate tied for maximum length counts as longest",
        "runs": runs, "paired_full_pl_minus_bt": paired, "seed_block_average_both_splits": block,
        "sign_tests_both_splits": {metric: sign_test([row[metric] for row in block.values() if metric in row])
                                    for metric in next(iter(block.values()), {})},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = {}
    for path in args.archives:
        with ZipFile(path) as z:
            for key, scores in read_pairs(z).items():
                if key in data and not all(np.array_equal(data[key][k], scores[k]) for k in scores):
                    raise ValueError(f"Conflicting scores for {key}")
                data[key] = scores
    if not data:
        raise ValueError("No archived per-prompt scores found")
    args.out.write_text(json.dumps(review(data), indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
