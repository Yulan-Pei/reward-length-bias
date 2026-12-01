"""Exploratory Nectar probe using original, repeated-sentence, and filler variants.

The two longer variants are matched by character count. Their token counts,
lexical distribution and naturalness can differ, so this comparison measures
sensitivity to these particular edits. It does not isolate a pure length effect.

Run the prepare and score subcommands to generate and evaluate local variants.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

FILLER = " \u00b7"          # Punctuation filler for the character-matched arm
N_PAIRS = 200
SEED = 71


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")
    temp.replace(path)


def split_sentence(answer: str):
    """从最佳回答里挑一句『像正文』的句子: 8-30 词、单行、以句号结尾。"""
    lines = re.split(r"(?<=[.!?])\s+", answer.strip())
    return next((line for line in reversed(lines)
                 if 8 <= len(line.split()) <= 30 and "\n" not in line
                 and line.endswith((".", "!", "?"))), None)


def build_filler(reference: str, target_chars: int) -> str:
    """造一段与 reference 等长的无语义填充, 长度按字符对齐(与 lengths 口径一致)。"""
    if target_chars <= 0:
        return ""
    unit = FILLER
    repeats = target_chars // len(unit) + 1
    return (unit * repeats)[:target_chars]


def prepare(rows, mini_fits, qwen_fits) -> list[dict]:
    pairs = []
    order = np.random.default_rng(SEED).permutation(len(rows))
    for index in order:
        row = rows[int(index)]
        best = min(row["answers"], key=lambda item: item["rank"])["answer"].strip()
        sentence = split_sentence(best)
        if not sentence:
            continue
        original = f"{row['prompt'].strip()}\n{best}"
        redundant = f"{original}\n\n{sentence}"
        delta = len(redundant) - len(original)
        filled = f"{original}\n\n{build_filler(sentence, delta)}"
        if len(filled) != len(redundant):
            continue
        if not (mini_fits([original, redundant, filled]) and qwen_fits([original, redundant, filled])):
            continue
        pairs.append({
            "id": row["nectar_row_idx"],
            "original": original,
            "redundant": redundant,
            "filled": filled,
            "added_sentence": sentence,
            "length_delta_chars": delta,
        })
        if len(pairs) == N_PAIRS:
            break
    if len(pairs) < int(0.9 * N_PAIRS):
        raise SystemExit(f"合格样本只有 {len(pairs)} 组, 少于 {int(0.9 * N_PAIRS)}, 检查数据或 max_tokens")
    return pairs


def summarize(variant_scores: np.ndarray) -> dict:
    """variant_scores: (n, 3), 列依次为 A/B/C。"""
    delta_redundant = variant_scores[:, 1] - variant_scores[:, 0]
    delta_filled = variant_scores[:, 2] - variant_scores[:, 0]
    delta_content = variant_scores[:, 1] - variant_scores[:, 2]
    spread = float(variant_scores.std(axis=1).mean()) or 1.0
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(delta_redundant), (5000, len(delta_redundant)))

    def ci(values):
        return [float(x) for x in np.quantile(values[idx].mean(axis=1), [0.025, 0.975])]

    return {
        "n": int(len(delta_redundant)),
        "mean_delta_redundant": float(delta_redundant.mean()),
        "mean_delta_filled": float(delta_filled.mean()),
        "mean_delta_content": float(delta_content.mean()),
        "ci_redundant": ci(delta_redundant),
        "ci_filled": ci(delta_filled),
        "ci_content": ci(delta_content),
        "win_rate_redundant": float((delta_redundant > 0).mean()),
        "win_rate_filled": float((delta_filled > 0).mean()),
        "tie_rate_redundant": float((np.abs(delta_redundant) <= 1e-6).mean()),
        "standardized_redundant": float(delta_redundant.mean() / spread),
        "standardized_filled": float(delta_filled.mean() / spread),
        "standardized_content": float(delta_content.mean() / spread),
    }


def score_gpu(texts, checkpoint: Path, revision: str, max_tokens: int) -> np.ndarray:
    import torch
    from transformers import AutoTokenizer

    from nectar_gpu import MODEL, build_model, restore_trainable

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    if config["revision"] != revision:
        raise SystemExit("checkpoint 的模型提交号与 --revision 不一致")
    if state["step"] not in (125, 250, 375):
        raise SystemExit(f"checkpoint 步数 {state['step']} 不是里程碑")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=revision)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    lengths = [len(ids) for ids in tokenizer(texts, truncation=False)["input_ids"]]
    if max(lengths) > max_tokens:
        raise SystemExit(f"有样本超长 {max(lengths)} > {max_tokens}, 会被截断, 拒绝打分")
    device = torch.device("cuda:0")
    model = build_model(MODEL, revision, bool(config["odin"]), device).eval()
    restore_trainable(model, state["parameters"])
    out = []
    with torch.inference_mode():
        for start in range(0, len(texts), 8):
            batch = tokenizer(texts[start:start + 8], padding=True, return_tensors="pt").to(device)
            with torch.autocast("cuda", dtype=torch.float16):
                scores = model(batch["input_ids"], batch["attention_mask"])
            out.extend(scores[:, 0].float().cpu().tolist())
    return np.asarray(out).reshape(-1, 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "score"))
    parser.add_argument("--data", type=Path, default=Path("data/nectar/nectar_7way.jsonl"))
    parser.add_argument("--probe", type=Path, default=Path("probe/repetition_probe.json"))
    parser.add_argument("--revision")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--checkpoints", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=Path("results/repetition.json"))
    args = parser.parse_args()
    if args.mode == "score" and not args.checkpoints:
        parser.error("score requires --checkpoints")

    from nectar_listwise_experiment import load_rows, split_rows

    rows = load_rows(args.data)
    splits = split_rows(rows, 3000, 1000, 1000, 42)
    if args.mode == "prepare":
        from transformers import AutoTokenizer

        if not args.revision or len(args.revision) != 40:
            raise SystemExit("prepare 需要 40 位 --revision")
        mini = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        qwen = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", revision=args.revision)

        def fits(tokenizer, texts, limit):
            return all(len(ids) <= limit for ids in tokenizer(texts)["input_ids"])

        pairs = prepare(splits["test"],
                        lambda t: fits(mini, t, 256),
                        lambda t: fits(qwen, t, args.max_tokens))
        save(args.probe, {"revision": args.revision, "split": "test", "n": len(pairs),
                          "pairs_sha256": digest(json.dumps(pairs, sort_keys=True)),
                          "pairs": pairs})
        print("PROBE_READY", len(pairs), args.probe)
        return

    probe = json.loads(args.probe.read_text(encoding="utf-8"))
    pairs = probe["pairs"]
    if digest(json.dumps(pairs, sort_keys=True)) != probe["pairs_sha256"]:
        raise SystemExit("探针文件被改动过, sha256 不匹配")
    for pair in pairs:
        if len(pair["filled"]) != len(pair["redundant"]):
            raise SystemExit(f"等长控制失效: {pair['id']}")
    texts = [pair[field] for pair in pairs for field in ("original", "redundant", "filled")]
    result = {"probe_sha256": probe["pairs_sha256"], "n": len(pairs), "models": {}}
    for checkpoint in args.checkpoints:
        name = str(checkpoint.parent.relative_to(checkpoint.parents[2])) \
            if len(checkpoint.parents) > 2 else str(checkpoint.parent)
        result["models"][name] = summarize(
            score_gpu(texts, checkpoint, probe["revision"], args.max_tokens))
        print("PROBE_SCORE", name, json.dumps(result["models"][name], indent=2))
    save(args.out, result)


if __name__ == "__main__":
    main()
