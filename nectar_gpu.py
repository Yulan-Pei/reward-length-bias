"""Train one resumable Qwen LoRA reward-model run on complete Nectar lists."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from nectar_listwise_experiment import (
    LOSSES, group_metrics, load_rows, ordered_candidates, preference_loss, split_rows,
)
from prepare_nectar import canonical_hash

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SPLIT_SIZES = (3000, 1000, 1000)


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def dataset(path, seed):
    rows = load_rows(path)
    ids = [row["nectar_row_idx"] for row in rows]
    if len(rows) != sum(SPLIT_SIZES) or len(set(ids)) != len(rows):
        raise ValueError("Expected the original 5,000 uniquely indexed Nectar rows")
    for row in rows:
        if sorted(answer["rank"] for answer in row["answers"]) != list(range(1, 8)):
            raise ValueError("Each row must have seven distinct ranks")
    splits = split_rows(rows, *SPLIT_SIZES, seed)
    seen = set()
    for name, group in splits.items():
        prompts = {" ".join(row["prompt"].split()) for row in group}
        if seen & prompts:
            raise ValueError(f"Exact normalized prompt overlap at {name} for split {seed}")
        seen.update(prompts)
    manifest = {
        "data_sha256": canonical_hash(rows), "split_seed": seed,
        "splits": {
            name: {"ids": [row["nectar_row_idx"] for row in group], "sha256": canonical_hash(group)}
            for name, group in splits.items()
        },
    }
    return splits, manifest


def tokenize_groups(rows, tokenizer, max_tokens, min_answer_tokens=0):
    groups = []
    if min_answer_tokens:
        separator = tokenizer.encode("\n", add_special_tokens=False)
        prompt_budget = max_tokens - min_answer_tokens - len(separator)
    for row in rows:
        texts, lengths = ordered_candidates(row)
        if min_answer_tokens:
            prompt_ids = tokenizer.encode(row["prompt"].strip(), add_special_tokens=False)
            if len(prompt_ids) > prompt_budget:
                prefix = prompt_ids[-prompt_budget:] + separator
                answers = [a["answer"].strip() for a in sorted(row["answers"], key=lambda a: a["rank"])]
                answer_ids = tokenizer(answers, add_special_tokens=False, truncation=True,
                                       max_length=min_answer_tokens)["input_ids"]
                groups.append(([prefix + ids for ids in answer_ids], lengths))
                continue
        tokens = tokenizer(texts, truncation=True, max_length=max_tokens)["input_ids"]
        groups.append((tokens, lengths))
    return groups


def last_token(hidden, mask):
    positions = torch.arange(mask.shape[1], device=mask.device)
    last = positions.masked_fill(~mask.bool(), -1).amax(dim=1)
    return hidden[torch.arange(len(hidden), device=hidden.device), last]


class RewardModel(nn.Module):
    def __init__(self, backbone, odin):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.config.hidden_size, 2 if odin else 1, bias=False)

    def forward(self, inputs, mask):
        hidden = self.backbone(input_ids=inputs, attention_mask=mask, use_cache=False).last_hidden_state
        with torch.autocast(hidden.device.type, enabled=False):
            return self.head(last_token(hidden, mask).float())


def build_model(model_id, revision, odin, device, attention=None):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModel

    options = {"attn_implementation": attention} if attention else {}
    backbone = AutoModel.from_pretrained(model_id, revision=revision, **options)
    backbone.config.use_cache = False
    backbone = get_peft_model(backbone, LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"], lora_dropout=0.0,
    ))
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return RewardModel(backbone, odin).to(device)


def batches(groups, indices, tokenizer, device):
    items = [groups[index] for index in indices]
    encoded = tokenizer.pad({"input_ids": [ids for tokens, _ in items for ids in tokens]},
                            return_tensors="pt").to(device)
    lengths = torch.as_tensor(np.stack([length for _, length in items]), device=device)
    return encoded["input_ids"], encoded["attention_mask"], lengths


def corr(scores, lengths):
    scores = scores - scores.mean(dim=1, keepdim=True)
    lengths = lengths - lengths.mean(dim=1, keepdim=True)
    return (scores * lengths).sum() / (scores.norm().clamp_min(1e-8) * lengths.norm().clamp_min(1e-8))


def ranking_objective(scores, lengths, objective, strength, head):
    if not strength:
        return preference_loss(scores[..., 0], objective)
    quality, length = scores.unbind(-1)
    orthogonal = F.cosine_similarity(head[0:1], head[1:2]).square().mean()
    return preference_loss(quality + length, objective) + strength * (
        corr(quality, lengths).abs() - corr(length, lengths) + orthogonal
    )


def backward_microbatch(loss, prompt_count, step_prompt_count, scaler):
    weighted = loss * (prompt_count / step_prompt_count)
    scaler.scale(weighted).backward()
    return weighted.detach().item()


def trainable_state(model):
    return {name: param.detach().cpu() for name, param in model.named_parameters() if param.requires_grad}


def restore_trainable(model, state):
    if set(state) != set(trainable_state(model)):
        raise ValueError("Adapter or reward head does not match checkpoint")
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in state:
                param.copy_(state[name])


def save_checkpoint(path, model, optimizer, scaler, state):
    temp = path.with_suffix(".tmp")
    torch.save({
        **state, "parameters": trainable_state(model), "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(), "cpu_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    }, temp)
    temp.replace(path)


def sync_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def diagnose_initial(model, groups, indices, tokenizer, device, microbatch):
    model.eval()
    variants = {key: [] for key in ("fp32", "fp32_padded", "fp32_single", "fp16", "fp16_padded")}
    indices_match = True
    for offset in range(0, len(indices), microbatch):
        inputs, mask, lengths = batches(groups, indices[offset : offset + microbatch], tokenizer, device)
        padded_inputs = F.pad(inputs, (0, 8), value=tokenizer.pad_token_id)
        padded_mask = F.pad(mask, (0, 8))
        widths = mask.sum(dim=1)
        positions = torch.arange(padded_mask.shape[1], device=device).expand_as(padded_mask).unsqueeze(-1)
        indices_match &= torch.equal(last_token(positions, padded_mask).flatten(), widths - 1)
        with torch.autocast(device.type, enabled=False):
            variants["fp32"].append(model(inputs, mask)[:, 0])
            variants["fp32_padded"].append(model(padded_inputs, padded_mask)[:, 0])
            singles = []
            for row, width in enumerate(widths.tolist()):
                singles.append(model(inputs[row:row + 1, :width], mask[row:row + 1, :width])[:, 0])
            variants["fp32_single"].append(torch.cat(singles))
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            variants["fp16"].append(model(inputs, mask)[:, 0])
            variants["fp16_padded"].append(model(padded_inputs, padded_mask)[:, 0])
    variants = {key: torch.cat(parts).reshape(-1, 7) for key, parts in variants.items()}
    scores = variants["fp16"]
    fp32_padding = (variants["fp32"] - variants["fp32_padded"]).abs().max().item()
    fp32_single = (variants["fp32"] - variants["fp32_single"]).abs().max().item()
    fp16_padding = (scores - variants["fp16_padded"]).abs().max().item()
    margins = torch.stack([scores[:, i] - scores[:, j]
                           for i in range(7) for j in range(i + 1, 7)], dim=1)
    bt = preference_loss(scores, "pairwise_bt")
    reference = F.softplus(-margins).mean()
    zero = preference_loss(torch.zeros_like(scores), "pairwise_bt")
    torch.testing.assert_close(bt, reference, atol=1e-6, rtol=0)
    torch.testing.assert_close(zero, zero.new_tensor(math.log(2)), atol=1e-6, rtol=0)
    return {
        "n_prompts": len(indices), "pairs_per_prompt": margins.shape[1],
        "initial_bt_loss": bt.item(), "reference_bt_loss": reference.item(),
        "zero_score_bt_loss": zero.item(), "score_std": scores.std(unbiased=False).item(),
        "margin_std": margins.std(unbiased=False).item(),
        "attention_backend": model.backbone.config._attn_implementation,
        "right_padding_indices_match": indices_match,
        "fp32_padding_max_abs_score_delta": fp32_padding,
        "fp32_unpadded_single_max_abs_score_delta": fp32_single,
        "fp16_padding_max_abs_score_delta": fp16_padding,
        "fp16_vs_fp32_max_abs_score_delta": (scores - variants["fp32"]).abs().max().item(),
        "fp32_tolerance": 0.001, "fp16_tolerance": 0.01,
        "padding_scores_close": indices_match and max(fp32_padding, fp32_single) <= 0.001 and fp16_padding <= 0.01,
    }


@torch.no_grad()
def evaluate(model, groups, tokenizer, device, amp, microbatch):
    model.eval()
    scores, lengths = [], []
    start = time.perf_counter()
    for offset in range(0, len(groups), microbatch):
        inputs, mask, lens = batches(groups, range(offset, min(offset + microbatch, len(groups))),
                                     tokenizer, device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            output = model(inputs, mask).reshape(len(lens), 7, -1)
        scores.append(output.cpu().numpy())
        lengths.append(lens.cpu().numpy())
    scores, lengths = np.concatenate(scores), np.concatenate(lengths)
    if not np.isfinite(scores).all():
        raise RuntimeError("Evaluation produced non-finite scores")
    return scores, lengths, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/nectar/nectar_7way.jsonl"))
    parser.add_argument("--manifest-only", type=Path)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--loss", choices=LOSSES, default="pairwise_bt")
    parser.add_argument("--odin", type=float, choices=(0.0, 0.001, 0.005), default=0.0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--revision", help="Exact 40-character Hugging Face model commit")
    parser.add_argument("--max-tokens", type=int, choices=(192, 256), default=256)
    parser.add_argument("--min-answer-tokens", type=int, default=0,
                        help="Reserve this many answer tokens for long prompts; keep the prompt suffix")
    parser.add_argument("--microbatch", type=int, choices=(1, 2, 4, 8), default=2)
    parser.add_argument("--max-steps", type=int, help="Pause after this many total optimizer steps")
    parser.add_argument("--eval", choices=("validation", "test", "none"), default="test")
    parser.add_argument("--full-validation", action="store_true",
                        help="Evaluate the complete validation split at intermediate checkpoints")
    parser.add_argument("--time-limit-minutes", type=float)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--diagnose-initial", action="store_true")
    parser.add_argument("--diagnose-only", action="store_true")
    parser.add_argument("--attention", choices=("sdpa", "eager"))
    args = parser.parse_args()
    if not 0 <= args.min_answer_tokens <= args.max_tokens - 8:
        parser.error("--min-answer-tokens must leave room for the prompt and separator")
    rows, manifest = dataset(args.data, args.split_seed)
    if args.manifest_only:
        args.manifest_only.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.manifest_only, manifest)
        return
    if not args.out or not re.fullmatch(r"[a-f0-9]{40}", args.revision or ""):
        parser.error("--out and a pinned --revision are required")
    if args.odin and (args.loss != "full_pl" or args.microbatch < 4):
        parser.error("ODIN requires Full PL and at least four prompt groups per forward pass")
    if args.max_steps is not None and args.max_steps <= 0:
        parser.error("--max-steps must be positive")
    if args.time_limit_minutes is not None and args.time_limit_minutes <= 0:
        parser.error("--time-limit-minutes must be positive")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required for training. --manifest-only works on CPU.")
    from transformers import AutoTokenizer
    import peft
    import transformers

    device = torch.device("cuda:0")
    amp = True
    torch.manual_seed(args.seed)
    config = {
        "model": MODEL, "revision": args.revision, "loss": args.loss, "odin": args.odin,
        "seed": args.seed, "split_seed": args.split_seed, "data_sha256": manifest["data_sha256"],
        "max_tokens": args.max_tokens, "microbatch": args.microbatch, "effective_batch": 8,
        "lr": 2e-4, "epochs": 1, "precision": "fp16 AMP",
    }
    if args.attention:
        config["attention"] = args.attention
    if args.min_answer_tokens:
        config["min_answer_tokens"] = args.min_answer_tokens
        config["prompt_truncation"] = "suffix"
    args.out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.out / "checkpoint.pt"
    if args.resume != checkpoint.exists():
        parser.error("Use --resume exactly when the output directory has a checkpoint")
    if args.resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["config"] != config:
            raise ValueError("Resume configuration differs from the checkpoint")
    else:
        state = {"config": config, "step": 0, "logs": []}
    write_json(args.out / "manifest.json", manifest)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=args.revision)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    groups = tokenize_groups(rows["train"], tokenizer, args.max_tokens, args.min_answer_tokens)
    model = build_model(MODEL, args.revision, bool(args.odin), device, args.attention)
    parameters = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=config["lr"])
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    if args.resume:
        restore_trainable(model, state["parameters"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device)

    order = np.random.default_rng(args.seed).permutation(len(groups))
    step_batch = config["effective_batch"]
    total = math.ceil(len(order) / step_batch)
    if args.diagnose_initial or args.diagnose_only:
        if args.resume or args.odin:
            parser.error("--diagnose-initial requires a fresh single-head run")
        initial = diagnose_initial(model, groups, order[:step_batch], tokenizer, device, args.microbatch)
        write_json(args.out / "initial_diagnostics.json", initial)
        print("Initial diagnostics:", initial, flush=True)
        if not initial["padding_scores_close"]:
            raise RuntimeError("Padding diagnostic failed. See initial_diagnostics.json for FP32 and FP16 comparisons.")
        if args.diagnose_only:
            return
    stop = min(args.max_steps or total, total)
    if stop < state["step"]:
        parser.error("--max-steps precedes saved progress")
    start = time.perf_counter()
    initial_step = state["step"]
    torch.cuda.reset_peak_memory_stats(device)
    model.train()
    for step in range(state["step"], stop):
        if args.time_limit_minutes and time.perf_counter() - start >= 60 * args.time_limit_minutes:
            break
        indices = order[step * step_batch : (step + 1) * step_batch]
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for offset in range(0, len(indices), args.microbatch):
            inputs, mask, lens = batches(groups, indices[offset : offset + args.microbatch],
                                         tokenizer, device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                scores = model(inputs, mask).reshape(len(lens), 7, -1)
            loss = ranking_objective(scores, lens, args.loss, args.odin, model.head.weight)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite ranking loss at step {step + 1}")
            total_loss += backward_microbatch(loss, len(lens), len(indices), scaler)
        scaler.unscale_(optimizer)
        grad = {
            "head": torch.isfinite(model.head.weight.grad).all().item()
                    and bool(model.head.weight.grad.abs().max().item()),
            "lora": any(param.grad is not None and torch.isfinite(param.grad).all().item()
                        and bool(param.grad.abs().max().item())
                        for name, param in model.named_parameters() if "lora_" in name),
        }
        norm = nn.utils.clip_grad_norm_(parameters, 1.0).item()
        scaler.step(optimizer)
        scaler.update()
        if not grad["head"] or not grad["lora"] or not math.isfinite(norm):
            raise RuntimeError("Invalid or missing reward-head / LoRA gradients")
        state["step"] = step + 1
        state["logs"].append({
            "step": step + 1, "loss": total_loss, "gradient_check": grad,
            "prompt_ids": [rows["train"][index]["nectar_row_idx"] for index in indices],
        })
        if (step + 1) % 50 == 0:
            print(state["logs"][-1], flush=True)
            save_checkpoint(checkpoint, model, optimizer, scaler, {
                key: state[key] for key in ("config", "step", "logs")
            })
    sync_cuda(device)
    train_seconds = time.perf_counter() - start
    save_checkpoint(checkpoint, model, optimizer, scaler, {
        key: state[key] for key in ("config", "step", "logs")
    })
    run_record = {
        "config": config, "steps": state["step"], "planned_steps": total,
        "steps_this_invocation": state["step"] - initial_step,
        "train_seconds": train_seconds, "gpu": torch.cuda.get_device_name(device),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "torch": str(torch.__version__), "transformers": transformers.__version__,
        "peft": peft.__version__, "cuda": torch.version.cuda, "logs": state["logs"],
    }
    invocation = 1
    while (args.out / f"run_inv{invocation}.json").exists():
        invocation += 1
    write_json(args.out / f"run_inv{invocation}.json", {
        **run_record, "start_step": initial_step, "resumed": args.resume,
        "logs": state["logs"][initial_step:],
    })
    write_json(args.out / "run.json", run_record)
    if args.eval != "none":
        if args.eval == "test" and state["step"] != total:
            raise SystemExit("Training paused. Resume before evaluating test.")
        sample = rows[args.eval]
        if state["step"] != total and not args.full_validation:
            sample = sample[:128]
        tokens = tokenize_groups(sample, tokenizer, args.max_tokens, args.min_answer_tokens)
        scores, lengths, elapsed = evaluate(model, tokens, tokenizer, device, amp, args.microbatch)
        score_path = args.out / f"{args.eval}_scores.npz"
        temp = score_path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, scores=scores[..., 0], lengths=lengths,
                            ids=[row["nectar_row_idx"] for row in sample])
        temp.replace(score_path)
        output = {"steps": state["step"], "seconds": elapsed, "n": len(sample),
                  "metrics": group_metrics(scores[..., 0], lengths)[0]}
        if args.odin:
            output["total_reward_metrics"] = group_metrics(scores.sum(-1), lengths)[0]
        write_json(args.out / f"{args.eval}.json", output)
        print(output)


if __name__ == "__main__":
    main()
