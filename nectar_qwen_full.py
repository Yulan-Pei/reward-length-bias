"""Train a Qwen2.5-1.5B reward model using the archived BT configuration."""
import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from nectar_gpu import dataset

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_TOKENS, MIN_ANS = 1024, 512
BATCH = 8          # 全参，bs=8，训练步数保持不变
MODEL_BATCH = 2    # 一次进显存的组数（梯度累积覆盖 BATCH）
SEED_STEPS = 40
EVAL_N = 1000      # 固定 1000 题验证集
SEEDS = [11, 12, 13, 14, 15, 16]


def encode_pair_meta(tok, prompt, answer, max_tokens, min_ans):
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    a_ids = tok(answer, add_special_tokens=False)["input_ids"]
    sep = tok("\n", add_special_tokens=False)["input_ids"]
    a_ids = a_ids[: max(0, max_tokens - len(sep) - 1)]
    p_budget = max(0, max_tokens - len(sep) - min(min_ans, len(a_ids)))
    if len(p_ids) > p_budget:
        p_ids = p_ids[-p_budget:] if p_budget > 0 else []
    ids = (p_ids + sep + a_ids)[:max_tokens]
    p_kept = min(len(p_ids), len(ids) - len(sep)) if len(ids) > len(sep) else 0
    return ids, max(0, len(ids) - p_kept - len(sep))


def tokenize_groups(rows, tok):
    out = []
    for row in rows:
        answers = sorted(row["answers"], key=lambda a: a["rank"])
        prompt = row["prompt"].strip()
        toks, kept = [], []
        for a in answers:
            ids, k = encode_pair_meta(tok, prompt, a["answer"].strip(), MAX_TOKENS, MIN_ANS)
            toks.append(ids)
            kept.append(k)
        out.append((toks, np.asarray(kept, dtype=np.float32)))
    return out


class RewardHead(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = torch.nn.Linear(backbone.config.hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        last = out.last_hidden_state
        idx = attention_mask.sum(1) - 1
        picked = last[torch.arange(last.shape[0], device=last.device), idx]
        return self.head(picked.float()).squeeze(-1)


BT_MASK = {}


def bt_loss(scores):
    n = scores.shape[1]
    key = (n, scores.device)
    if key not in BT_MASK:
        BT_MASK[key] = torch.triu(torch.ones(n, n, dtype=torch.bool, device=scores.device), diagonal=1)
    diff = scores[:, :, None] - scores[:, None, :]
    return F.softplus(-diff[:, BT_MASK[key]]).mean()


def pad_batch(items, tok, device):
    flat = [ids for toks, _ in items for ids in toks]
    enc = tok.pad({"input_ids": flat}, return_tensors="pt", padding=True).to(device)
    return enc["input_ids"], enc["attention_mask"], np.stack([k for _, k in items])


def metrics(s, L):
    cs, cl = s - s.mean(1, keepdims=True), L - L.mean(1, keepdims=True)
    den = np.sqrt((cs ** 2).sum(1) * (cl ** 2).sum(1))
    r = np.full(len(s), np.nan)
    ok = den > 0
    r[ok] = (cs[ok] * cl[ok]).sum(1) / den[ok]
    # 全池化相关（between/within 混合口径）
    cs_all, cl_all = s.ravel() - s.mean(), L.ravel() - L.mean()
    den_all = np.sqrt((cs_all ** 2).sum() * (cl_all ** 2).sum())
    within_den = np.linalg.norm(cs) * np.linalg.norm(cl)
    within_r = float((cs * cl).sum() / within_den) if within_den else None
    mean_scores = s.mean(axis=1) - s.mean()
    mean_lengths = L.mean(axis=1) - L.mean()
    mean_den = np.linalg.norm(mean_scores) * np.linalg.norm(mean_lengths)
    prompt_mean_r = float(mean_scores @ mean_lengths / mean_den) if mean_den else None
    # 平局感知
    pw = np.mean([np.sign(s[:, i] - s[:, j]) * 0.5 + 0.5
                  for i in range(s.shape[1]) for j in range(i + 1, s.shape[1])])
    mx = s.max(1, keepdims=True)
    top_mask = s == mx
    top1 = float((top_mask[:, 0] / top_mask.sum(1)).mean())
    longest = L == L.max(axis=1, keepdims=True)
    longest_rate = float(((top_mask & longest).sum(1) / top_mask.sum(1)).mean())
    return {
        "pairwise": float(pw),
        "row_r": float(r[ok].mean()) if ok.any() else None,
        "within_r": within_r,
        "prompt_mean_r": prompt_mean_r,
        "top1": top1,
        "longest_rate": longest_rate,
        "pooled_r": float((cs_all * cl_all).sum() / den_all) if den_all else None,
    }


@torch.no_grad()
def evaluate(model, groups, tok, device, mb=4):
    model.eval()
    sc, ln = [], []
    for off in range(0, len(groups), mb):
        ids, mask, lens = pad_batch(groups[off:off + mb], tok, device)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(ids, mask).reshape(len(lens), -1)
        sc.append(out.float().cpu().numpy())
        ln.append(lens)
    model.train()
    return np.concatenate(sc).astype(np.float64), np.concatenate(ln).astype(np.float64)


def run_seed(seed, tr, va, tok, device, out, revision, validation_ids):
    from transformers import AutoModel

    out_p = out / f"seed_{seed}.json"
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(seed)
    np.random.seed(seed)
    t_start = time.perf_counter()

    backbone = AutoModel.from_pretrained(MODEL, revision=revision, dtype=torch.float16,
                                         attn_implementation="sdpa").to(device)
    backbone.config.use_cache = False
    backbone.gradient_checkpointing_enable()
    backbone.enable_input_require_grads()
    model = RewardHead(backbone).to(device)

    import bitsandbytes as bnb
    opt = bnb.optim.AdamW8bit([p for p in model.parameters() if p.requires_grad],
                              lr=1e-5, weight_decay=0.0)

    base_scores, base_lengths = evaluate(model, va, tok, device)
    base_m = metrics(base_scores, base_lengths)

    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(tr), generator=gen).tolist()
    cur = 0
    model.train()
    for step in range(SEED_STEPS):
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for _ in range(BATCH // MODEL_BATCH):
            idx = []
            for _ in range(MODEL_BATCH):
                idx.append(perm[cur])
                cur = (cur + 1) % len(perm)
            ids, mask, _ = pad_batch([tr[i] for i in idx], tok, device)
            with torch.autocast("cuda", dtype=torch.float16):
                sc = model(ids, mask).reshape(len(idx), 7)
                loss = bt_loss(sc) / (BATCH // MODEL_BATCH)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite loss at seed {seed}, step {step + 1}")
            loss.backward()
            tot += float(loss.detach()) * (BATCH // MODEL_BATCH)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (step + 1) % 10 == 0:
            print(f"  seed{seed} step{step+1} loss={tot/(BATCH//MODEL_BATCH):.4f}",
                  flush=True)

    scores, lengths = evaluate(model, va, tok, device)
    np.savez_compressed(out / f"seed_{seed}_validation_scores.npz", ids=validation_ids,
                        base_scores=base_scores, scores=scores, lengths=lengths)
    ft = {
        "seed": seed, "step": SEED_STEPS, "n_eval": len(va),
        "peak_gib": round(torch.cuda.max_memory_reserved(device) / 2**30, 2),
        "elapsed_seconds": time.perf_counter() - t_start,
        "base": base_m, "validation": metrics(scores, lengths),
    }
    out_p.write_text(json.dumps(ft, indent=2, allow_nan=False), encoding="utf-8")
    print(f"[done] seed {seed} {ft['validation']}", flush=True)

    del opt, model, backbone
    gc.collect()
    torch.cuda.empty_cache()
    return ft


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/nectar/nectar_7way.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--revision", help="Optional pinned Hugging Face model revision")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must be unique")
    if not torch.cuda.is_available():
        parser.error("CUDA GPU required")
    from transformers import AutoTokenizer

    splits, manifest = dataset(args.data, seed=42)
    args.out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda:0")
    tok = AutoTokenizer.from_pretrained(MODEL, revision=args.revision)
    tok.padding_side = "right"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    train = tokenize_groups(splits["train"], tok)
    valid = tokenize_groups(splits["validation"][:EVAL_N], tok)
    ids = manifest["splits"]["validation"]["ids"][:EVAL_N]
    config = {
        "model": MODEL, "revision": args.revision, "seeds": args.seeds,
        "max_tokens": MAX_TOKENS, "min_answer_tokens": MIN_ANS,
        "optimizer": "AdamW8bit", "learning_rate": 1e-5, "steps": SEED_STEPS,
        "effective_batch": BATCH, "microbatch": MODEL_BATCH,
        "data_sha256": manifest["data_sha256"], "split_seed": 42,
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    results = [run_seed(seed, train, valid, tok, device, args.out, args.revision, ids)
               for seed in args.seeds]
    (args.out / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
