"""Compare archived all-tie groups with exact Qwen token collisions."""
import argparse
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from nectar_review_corrected import read_pairs

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
LIMIT = 256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--scores", type=Path, nargs="+", required=True)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    with args.data.open(encoding="utf-8") as source:
        dataset = {}
        for line in source:
            row = json.loads(line)
            dataset[row["nectar_row_idx"]] = row
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, cache_dir=args.cache)
    summaries, cached_ids = {}, {}
    for path in args.scores:
        with ZipFile(path) as z:
            for (split, seed, step, loss), run in read_pairs(z).items():
                ids = tuple(map(int, run["ids"]))
                if ids not in cached_ids:
                    full, cut, prompt_only = [], [], []
                    for start in range(0, len(ids), 64):
                        texts, prompts = [], []
                        for rid in ids[start : start + 64]:
                            row = dataset[rid]
                            prompt = row["prompt"].strip()
                            answers = sorted(row["answers"], key=lambda x: x["rank"])
                            texts.extend(f"{prompt}\n{a['answer'].strip()}" for a in answers)
                            prompts.append(prompt)
                        encoded = tokenizer(texts, truncation=False)["input_ids"]
                        truncated = tokenizer(texts, truncation=True, max_length=LIMIT)["input_ids"]
                        for i in range(0, len(encoded), 7):
                            full.append(len({tuple(s) for s in encoded[i : i + 7]}) == 1)
                            cut.append(len({tuple(s) for s in truncated[i : i + 7]}) == 1)
                        prompt_only.extend(len(t) >= LIMIT for t in tokenizer(prompts)["input_ids"])
                    cached_ids[ids] = tuple(np.asarray(v) for v in (full, cut, prompt_only))
                full, cut, prompt_only = cached_ids[ids]
                tied = np.ptp(run["scores"], axis=1) == 0
                key = f"{split}|{seed}|{step}|{loss}"
                summaries[key] = {
                    "n": len(ids), "all_scores_tied": int(tied.sum()),
                    "all_token_ids_equal_after_truncation": int(cut.sum()),
                    "all_token_ids_equal_without_truncation": int(full.sum()),
                    "all_token_ids_equal_only_after_truncation": int((cut & ~full).sum()),
                    "score_tie_with_identical_inputs": int((tied & cut).sum()),
                    "score_tie_with_distinct_inputs": int((tied & ~cut).sum()),
                    "identical_inputs_without_score_tie": int((cut & ~tied).sum()),
                    "long_prompt_among_tied": int((prompt_only & tied).sum()),
                }
    args.out.write_text(json.dumps({"model": MODEL, "revision": REVISION, "max_tokens": LIMIT,
                                   "runs": summaries}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
