"""Run matched Nectar LoRA checkpoints with a reserved answer budget."""
import argparse
import concurrent.futures
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from nectar_gpu import MODEL, dataset, tokenize_groups


REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
SEEDS = (23, 37, 51, 11)
STAGES = (125, 250, 375)
LOSSES = ("pairwise_bt", "full_pl")
ANSWER_TOKENS = 128
SOURCE = Path(__file__).resolve().parent
EXPECTED_DATA_HASH = "ef478ca4aebdbcadb43fb6342058f9ee6601e32b752c6075d8959fdf67e582cd"


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def validate_score(path, ids):
    with np.load(path, allow_pickle=False) as values:
        if not np.array_equal(ids, values["ids"]) or values["scores"].shape != (len(ids), 7):
            raise RuntimeError(f"Unexpected prompt IDs or candidate dimensions in {path}")
        if not np.isfinite(values["scores"]).all():
            raise RuntimeError(f"Non-finite scores in {path}")


def train(card, seed, objective, manifest, data, root):
    out = root / f"seed{seed}" / objective
    out.mkdir(parents=True, exist_ok=True)
    for step in STAGES:
        target = out / f"validation_scores_{step}.npz"
        if target.exists():
            validate_score(target, manifest["splits"]["validation"]["ids"])
            continue
        cmd = [
            sys.executable, "-u", str(SOURCE / "nectar_gpu.py"), "--data", str(data),
            "--revision", REVISION, "--attention", "sdpa", "--split-seed", "42",
            "--seed", str(seed), "--loss", objective, "--microbatch", "2",
            "--max-tokens", "256", "--min-answer-tokens", str(ANSWER_TOKENS),
            "--out", str(out), "--max-steps", str(step), "--eval", "validation", "--full-validation",
        ]
        if (out / "checkpoint.pt").exists():
            cmd.append("--resume")
        print(f"start card={card} seed={seed} objective={objective} target={step}", flush=True)
        log = out / f"stage_{step}.log"
        with log.open("a", encoding="utf-8") as handle:
            code = subprocess.call(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(card)),
                                   stdout=handle, stderr=subprocess.STDOUT)
        if code:
            raise RuntimeError(f"{out.name} seed={seed} step={step} exited {code}\n"
                               + log.read_text(encoding="utf-8", errors="replace")[-3500:])
        validate_score(out / "validation_scores.npz", manifest["splits"]["validation"]["ids"])
        run = json.loads((out / "run.json").read_text(encoding="utf-8"))
        if run["steps"] != step or run["config"]["data_sha256"] != EXPECTED_DATA_HASH:
            raise RuntimeError(f"Wrong step or dataset in {out}")
        shutil.copy2(out / "run.json", out / f"run_{step}.json")
        temp = out / f"validation_scores_{step}.tmp"
        shutil.copy2(out / "validation_scores.npz", temp)
        temp.replace(target)
        print(f"done seed={seed} objective={objective} step={step}", flush=True)


def audit_inputs(splits, tokenizer):
    stats = {}
    for split, rows in splits.items():
        baseline = tokenize_groups(rows, tokenizer, 256)
        fixed = tokenize_groups(rows, tokenizer, 256, ANSWER_TOKENS)
        ids = [row["nectar_row_idx"] for row in rows]
        encoded = lambda groups: [len({tuple(x) for x in v}) for v, _ in groups]
        before, after = encoded(baseline), encoded(fixed)
        stats[split] = {
            "n": len(rows),
            "old_all_equal_ids": [rid for rid, n in zip(ids, before) if n == 1],
            "new_all_equal_ids": [rid for rid, n in zip(ids, after) if n == 1],
            "old_any_collision_n": sum(n < 7 for n in before),
            "new_any_collision_n": sum(n < 7 for n in after),
            "changed_groups": sum(a[0] != b[0] for a, b in zip(baseline, fixed)),
        }
        if not all(0 < len(tokens) <= 256 for group, _ in fixed for tokens in group):
            raise RuntimeError(f"Invalid sequence length in {split}")
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/nectar/nectar_7way.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    root = args.out
    splits, manifest = dataset(args.data, 42)
    if manifest["data_sha256"] != EXPECTED_DATA_HASH:
        raise RuntimeError(f"Dataset hash mismatch: {manifest['data_sha256']}")
    cards = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())][:2]
    if not cards:
        raise RuntimeError("A CUDA GPU is required")
    if len(set(cards)) != 1:
        cards = cards[:1]
    root.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    save_json(root / "manifest.json", manifest)
    save_json(root / "input_audit.json", audit_inputs(splits, tokenizer))
    save_json(root / "study.json", {"seeds": SEEDS, "steps": STAGES, "cards": cards,
                                  "revision": REVISION, "min_answer_tokens": ANSWER_TOKENS,
                                  "runner_sha256": hashlib.sha256((SOURCE / "nectar_gpu.py").read_bytes()).hexdigest()})
    print(f"Starting {len(SEEDS)} paired runs with {cards}", flush=True)
    free = queue.Queue()
    for index in range(len(cards)):
        free.put(index)

    def run(seed, objective):
        card = free.get()
        try:
            train(card, seed, objective, manifest, args.data, root)
        finally:
            free.put(card)

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(cards)) as pool:
        futures = [pool.submit(run, seed, loss) for seed in SEEDS for loss in LOSSES]
        for future in concurrent.futures.as_completed(futures):
            future.result()
    with ZipFile(root / "results.tmp", "w", ZIP_DEFLATED) as archive:
        for pattern in ("*.json", "seed*/**/run_*.json", "seed*/**/validation_scores_*.npz", "seed*/**/stage_*.log"):
            for path in sorted(root.glob(pattern)):
                if path.name.startswith("run_inv"):
                    continue
                archive.write(path, str(path.relative_to(root)).replace(os.sep, "/"))
    (root / "results.tmp").replace(root / "results.zip")
    print("Complete", flush=True)


if __name__ == "__main__":
    main()
