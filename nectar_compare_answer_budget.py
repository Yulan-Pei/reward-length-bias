"""Evaluate the answer-budget rerun and compare matched archived predictions."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from nectar_review_corrected import metrics, read_pairs, review, sign_test


LOSSES = ("pairwise_bt", "full_pl")
SORT_METRICS = ("top1_expected", "ndcg_expected", "pairwise_half_ties")
EXPECTED_DATA_HASH = "ef478ca4aebdbcadb43fb6342058f9ee6601e32b752c6075d8959fdf67e582cd"


def paired_seed_and_prompt_interval(deltas, repeats=4000):
    values = np.asarray(deltas)
    rng = np.random.default_rng(42)
    seeds, prompts = values.shape
    boot = np.empty(repeats)
    for i in range(repeats):
        si = rng.integers(seeds, size=seeds)
        pi = rng.integers(prompts, size=prompts)
        boot[i] = values[np.ix_(si, pi)].mean()
    return np.quantile(boot, [0.025, 0.975]).tolist()


def compare(before, after):
    matched = sorted(set(before) & set(after))
    baseline_checkpoints = {k for k in matched if k[2] == 375 and k[3] in LOSSES}
    if len(baseline_checkpoints) != 6:
        raise ValueError("Expected three historical seeds for BT and Full PL")
    comparisons = {}
    for key in sorted(baseline_checkpoints):
        a, b = before[key], after[key]
        if not all(np.array_equal(a[field], b[field]) for field in ("ids", "lengths")):
            raise ValueError(f"Prompt data changed for {key}")
        collapsed = np.ptp(a["scores"], axis=1) == 0
        results = {"old": {}, "new": {}}
        for name, entry in (("old", a), ("new", b)):
            for label, keep in (("all", np.ones(len(collapsed), dtype=bool)),
                                ("previously_all_tied", collapsed),
                                ("previously_distinguishable", ~collapsed)):
                results[name][label], _ = metrics(entry["scores"][keep], entry["lengths"][keep])
        comparisons["|".join(map(str, key))] = results
    return comparisons


def seed_intervals(new):
    result = {}
    for step in (125, 250, 375):
        seeds = sorted(seed for split, seed, n, loss in new
                       if split == "validation" and n == step and loss == LOSSES[0])
        deltas = {metric: [] for metric in (*SORT_METRICS, "row_r")}
        reference_ids = new[("validation", seeds[0], step, LOSSES[0])]["ids"]
        for seed in seeds:
            pair = []
            for loss in LOSSES:
                run = new[("validation", seed, step, loss)]
                if not np.array_equal(reference_ids, run["ids"]):
                    raise ValueError(f"Prompt order differs for seed {seed} {loss}")
                _, per_row = metrics(run["scores"], run["lengths"])
                pair.append(per_row)
            for metric in deltas:
                deltas[metric].append(pair[1][metric] - pair[0][metric])
        result[step] = {
            metric: {
                "by_training_seed": dict(zip(seeds, [float(v.mean()) for v in values])),
                "mean_delta": float(np.mean(values)),
                "seed_and_prompt_bootstrap_95": paired_seed_and_prompt_interval(values),
                "seed_sign_test": sign_test([float(v.mean()) for v in values]),
            } for metric, values in deltas.items()
        }
    return result


def verify_runs(archive, scores):
    manifest = json.loads(archive.read("manifest.json"))
    if manifest["data_sha256"] != EXPECTED_DATA_HASH or manifest["split_seed"] != 42:
        raise ValueError("Kaggle manifest differs from the original run")
    invocation_gpu_seconds = 0
    for seed in (11, 23, 37, 51):
        for step in (125, 250, 375):
            orders = []
            for loss in LOSSES:
                run = json.loads(archive.read(f"seed{seed}/{loss}/run_{step}.json"))
                cfg, log = run["config"], run["logs"]
                expected = (seed, loss, 42, 256, 128, 2, 8, "sdpa", EXPECTED_DATA_HASH)
                fields = ("seed", "loss", "split_seed", "max_tokens", "min_answer_tokens", "microbatch",
                          "effective_batch", "attention", "data_sha256")
                if tuple(cfg[k] for k in fields) != expected or run["steps"] != step or len(log) != step:
                    raise ValueError(f"Unexpected config or log length in seed {seed}, {loss}, step {step}")
                orders.append([tuple(item["prompt_ids"]) for item in log])
                if not np.array_equal(scores[("validation", seed, step, loss)]["ids"],
                                      manifest["splits"]["validation"]["ids"]):
                    raise ValueError("Score archive IDs differ from the manifest")
                invocation_gpu_seconds += run["train_seconds"]
            if orders[0] != orders[1]:
                raise ValueError(f"Training prompt order differs in seed {seed} at {step}")
    return {"data_sha256": EXPECTED_DATA_HASH, "training_prompt_orders_match": True,
            "checkpoint_count": 24, "summed_training_seconds": invocation_gpu_seconds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with ZipFile(args.old) as old, ZipFile(args.new) as new:
        before, after = read_pairs(old), read_pairs(new)
        expected = {("validation", seed, step, loss) for seed in (11, 23, 37, 51)
                    for step in (125, 250, 375) for loss in LOSSES}
        if not expected <= set(after):
            raise ValueError(f"Missing rerun scores for {sorted(expected - set(after))}")
        output = {
            "input_audit": json.loads(new.read("input_audit.json")),
            "study": json.loads(new.read("study.json")),
            "verification": verify_runs(new, after),
            "rerun": review(after),
            "matched_historical_comparison_at_375": compare(before, after),
            "rerun_seed_and_prompt_uncertainty": seed_intervals(after),
            "row_r_note": "The crossed seed/prompt interval uses row_r with undefined prompt contributions set to zero.",
        }
    args.out.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
