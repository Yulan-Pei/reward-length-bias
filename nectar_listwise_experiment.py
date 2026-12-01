"""BT, top-1 PL, full PL, and ODIN-style heads on seven-way Nectar rankings."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import tempfile
import time
from pathlib import Path

os.environ.setdefault("USE_TF", "0")

import numpy as np
import torch
import torch.nn.functional as F

from nectar_metrics import group_metrics, ndcg_at_k
from prepare_nectar import canonical_hash


LOSSES = ("pairwise_bt", "top1_pl", "full_pl")
SEEDS = (11, 22, 33, 44, 55)
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_SEQUENCE_LENGTH = 256
ODIN_CACHE_FORMAT = 1


def load_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def ordered_candidates(row: dict) -> tuple[list[str], np.ndarray]:
    answers = sorted(row["answers"], key=lambda item: item["rank"])
    prompt = row["prompt"].strip()
    texts = [f"{prompt}\n{answer['answer'].strip()}" for answer in answers]
    lengths = np.asarray([len(answer["answer"].strip()) for answer in answers], dtype=np.float32)
    return texts, lengths


def split_rows(rows: list[dict], train_n: int, val_n: int, test_n: int, seed: int):
    if train_n + val_n + test_n > len(rows):
        raise ValueError("requested split is larger than the prepared subset")
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    selected = [rows[index] for index in order[: train_n + val_n + test_n]]
    return {
        "train": selected[:train_n],
        "validation": selected[train_n : train_n + val_n],
        "test": selected[train_n + val_n :],
    }


def embedding_cache_key(splits, model, revision, rows_per_chunk):
    identity = {
        "format": ODIN_CACHE_FORMAT,
        "model": model,
        "revision": revision,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "rows_per_chunk": rows_per_chunk,
        "splits": {name: canonical_hash(rows) for name, rows in splits.items()},
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()


def save_embedding_cache(path, **arrays):
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temporary_path = Path(temporary.name)
            np.savez_compressed(temporary, **arrays)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def load_or_encode(make_model, splits: dict, cache_path: Path, batch_size: int,
                   model_id: str, revision: str | None, rows_per_chunk: int = 100):
    key = embedding_cache_key(splits, model_id, revision, rows_per_chunk)
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if "cache_key" in cached and cached["cache_key"].item() == key:
                return {
                    name: (cached[f"{name}_embeddings"], cached[f"{name}_lengths"])
                    for name in splits
                }
    payload = {"cache_key": np.asarray(key)}
    result = {}
    chunk_dir = cache_path.parent / f"{cache_path.stem}_{key}"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    model = None
    for name, rows in splits.items():
        embedding_chunks, length_chunks = [], []
        for start in range(0, len(rows), rows_per_chunk):
            chunk_path = chunk_dir / f"{name}_{start:05d}.npz"
            chunk_rows = rows[start : start + rows_per_chunk]
            if chunk_path.exists():
                with np.load(chunk_path, allow_pickle=False) as chunk:
                    chunk_embeddings, chunk_lengths = chunk["embeddings"], chunk["lengths"]
            else:
                if model is None:
                    model = make_model()
                flat_texts, lengths = [], []
                for row in chunk_rows:
                    texts, row_lengths = ordered_candidates(row)
                    flat_texts.extend(texts)
                    lengths.append(row_lengths)
                chunk_embeddings = model.encode(
                    flat_texts,
                    batch_size=batch_size,
                    show_progress_bar=True,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                ).astype(np.float32).reshape(len(chunk_rows), 7, -1)
                chunk_lengths = np.stack(lengths).astype(np.float32)
                save_embedding_cache(chunk_path, embeddings=chunk_embeddings, lengths=chunk_lengths)
            embedding_chunks.append(chunk_embeddings)
            length_chunks.append(chunk_lengths)
            print(f"encoded {name}: {min(start + rows_per_chunk, len(rows))}/{len(rows)}")
        embeddings = np.concatenate(embedding_chunks)
        length_array = np.concatenate(length_chunks)
        result[name] = (embeddings, length_array)
        payload[f"{name}_embeddings"] = embeddings
        payload[f"{name}_lengths"] = length_array
    save_embedding_cache(cache_path, **payload)
    return result


def preference_loss(scores: torch.Tensor, kind: str) -> torch.Tensor:
    """Ranks are already best-to-worst along axis 1."""
    if kind == "pairwise_bt":
        differences = scores[:, :, None] - scores[:, None, :]
        mask = torch.triu(torch.ones(scores.shape[1], scores.shape[1], dtype=torch.bool), diagonal=1)
        return F.softplus(-differences[:, mask]).mean()
    if kind == "top1_pl":
        return (-scores[:, 0] + torch.logsumexp(scores, dim=1)).mean()
    if kind == "full_pl":
        stages = [(-scores[:, index] + torch.logsumexp(scores[:, index:], dim=1))
                  for index in range(scores.shape[1] - 1)]
        return torch.stack(stages, dim=1).mean()
    raise ValueError(f"unknown loss: {kind}")


def centered_correlation(values: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Within-prompt Pearson correlation, pooled after group centering."""
    x = values - values.mean(dim=1, keepdim=True)
    y = lengths - lengths.mean(dim=1, keepdim=True)
    return (x * y).sum() / (torch.sqrt(x.square().sum() * y.square().sum()) + 1e-8)


def train_head(embeddings: np.ndarray, lengths: np.ndarray, kind: str, seed: int,
               odin: bool, epochs: int, learning_rate: float, lambda_length: float,
               lambda_orthogonal: float, batch_size: int):
    torch.manual_seed(seed)
    x = torch.from_numpy(embeddings)
    length = torch.from_numpy(lengths)
    length = (length - length.mean()) / (length.std() + 1e-6)
    dimension = embeddings.shape[-1]
    quality = torch.nn.Parameter(torch.randn(dimension) * 0.02)
    parameters = [quality]
    length_head = None
    if odin:
        length_head = torch.nn.Parameter(torch.randn(dimension) * 0.02)
        parameters.append(length_head)
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1e-3)
    generator = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator)
        epoch_losses = []
        for start in range(0, len(x), batch_size):
            indices = order[start : start + batch_size]
            batch_x, batch_length = x[indices], length[indices]
            q = batch_x @ quality
            if odin:
                ell = batch_x @ length_head
                total = q + ell
                corr_q = centered_correlation(q, batch_length)
                corr_l = centered_correlation(ell, batch_length)
                cosine = F.cosine_similarity(quality[None, :], length_head[None, :]).squeeze()
                regularizer = lambda_length * (corr_q.abs() - corr_l) + lambda_orthogonal * cosine.square()
            else:
                total = q
                regularizer = torch.zeros((), dtype=total.dtype)
            loss = preference_loss(total, kind) + regularizer
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_losses.append(float(loss.detach()))
        losses.append(float(np.mean(epoch_losses)))
    return {
        "quality": quality.detach().numpy(),
        "length": None if length_head is None else length_head.detach().numpy(),
        "losses": losses,
    }


def bootstrap_ci(values: np.ndarray, seed: int, repetitions: int = 2000):
    rng = np.random.default_rng(seed)
    estimates = np.empty(repetitions, dtype=np.float32)
    for index in range(repetitions):
        sample = rng.integers(0, len(values), len(values))
        estimates[index] = values[sample].mean()
    return [float(x) for x in np.quantile(estimates, [0.025, 0.975])]


def wilson_interval(successes: int, total: int, z: float = 1.96) -> list[float]:
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    radius = z * np.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return [float(center - radius), float(center + radius)]


def paired_bootstrap_comparison(first_scores: np.ndarray, second_scores: np.ndarray,
                                lengths: np.ndarray, seed: int = 42,
                                repetitions: int = 5000) -> dict:
    """Prompt-level paired bootstrap; deltas are second minus first."""
    metric_keys = ("top1_accuracy", "pairwise_accuracy", "ndcg_at_7",
                   "reward_length_correlation", "longest_selected_rate")
    first_metrics = group_metrics(first_scores, lengths)[0]
    second_metrics = group_metrics(second_scores, lengths)[0]
    observed = {key: second_metrics[key] - first_metrics[key] for key in metric_keys}
    rng = np.random.default_rng(seed)
    samples = {key: np.empty(repetitions, dtype=np.float32) for key in metric_keys}
    for iteration in range(repetitions):
        indices = rng.integers(0, len(lengths), len(lengths))
        first = group_metrics(first_scores[indices], lengths[indices])[0]
        second = group_metrics(second_scores[indices], lengths[indices])[0]
        for key in metric_keys:
            samples[key][iteration] = second[key] - first[key]
    return {
        "direction": "second_minus_first",
        "first": first_metrics,
        "second": second_metrics,
        "delta": {
            key: {
                "estimate": float(observed[key]),
                "ci_95": [float(value) for value in np.quantile(samples[key], [0.025, 0.975])],
            }
            for key in metric_keys
        },
        "repetitions": repetitions,
        "seed": seed,
    }


def hierarchical_paired_bootstrap_comparison(first_score_runs: list[np.ndarray],
                                             second_score_runs: list[np.ndarray],
                                             lengths: np.ndarray, seed: int = 43,
                                             repetitions: int = 5000) -> dict:
    """Paired bootstrap over both optimization seeds and prompts."""
    first_stack = np.stack(first_score_runs)
    second_stack = np.stack(second_score_runs)
    metric_keys = ("top1_accuracy", "pairwise_accuracy", "ndcg_at_7",
                   "reward_length_correlation", "longest_selected_rate")
    first_metrics = group_metrics(first_stack.mean(axis=0), lengths)[0]
    second_metrics = group_metrics(second_stack.mean(axis=0), lengths)[0]
    rng = np.random.default_rng(seed)
    samples = {key: np.empty(repetitions, dtype=np.float32) for key in metric_keys}
    for iteration in range(repetitions):
        seed_indices = rng.integers(0, len(first_stack), len(first_stack))
        prompt_indices = rng.integers(0, len(lengths), len(lengths))
        first_scores = first_stack[seed_indices].mean(axis=0)[prompt_indices]
        second_scores = second_stack[seed_indices].mean(axis=0)[prompt_indices]
        sampled_lengths = lengths[prompt_indices]
        first = group_metrics(first_scores, sampled_lengths)[0]
        second = group_metrics(second_scores, sampled_lengths)[0]
        for key in metric_keys:
            samples[key][iteration] = second[key] - first[key]
    return {
        "direction": "second_minus_first",
        "resampling_units": ["optimization_seed", "prompt"],
        "delta": {
            key: {
                "estimate": float(second_metrics[key] - first_metrics[key]),
                "ci_95": [float(value) for value in np.quantile(samples[key], [0.025, 0.975])],
            }
            for key in metric_keys
        },
        "repetitions": repetitions,
        "seed": seed,
    }


def summarize_runs(runs: list[dict]) -> dict:
    summary = {}
    for key in runs[0]["metrics"]:
        values = [run["metrics"][key] for run in runs if run["metrics"][key] is not None]
        summary[key] = {"mean": float(np.mean(values)), "std": float(np.std(values, ddof=1)), "values": values}
    return summary


def render_report(result: dict, split_stability: dict | None = None,
                  odin_sweep: dict | None = None) -> str:
    historical = result.get("metric_version") != "expected_score_ties_v1"
    metric_note = (
        "> 历史快照采用首位置解平局。Top-1、NDCG 和切片数据需按新口径重算。"
        if historical else
        "Top-1 与 NDCG 对同分候选在并列名次内取期望，回答并列最长时都计入最长。"
    )
    if not historical:
        bt = next(method["summary"] for method in result["methods"]
                  if method["loss"] == "pairwise_bt" and not method["odin"])
        metric_note += (
            f" BT 单头最高分并列题比例为 {bt['top_score_tie_rate']['mean']:.2%}，"
            f"七条全同分的题比例为 {bt['all_score_tie_rate']['mean']:.2%}。"
        )
    rows = []
    slice_rows = []
    for method in result["methods"]:
        summary = method["summary"]
        label = (f"ODIN-Q (λ={result['training']['lambda_length']:g})"
                 if method["odin"] else "single")
        rows.append(
            f"| {method['loss']} | {label} | "
            f"{summary['top1_accuracy']['mean']:.4f} ± {summary['top1_accuracy']['std']:.4f} | "
            f"{summary['pairwise_accuracy']['mean']:.4f} | {summary['ndcg_at_7']['mean']:.4f} | "
            f"{summary['reward_length_correlation']['mean']:+.4f} | {summary['longest_selected_rate']['mean']:.4f} |"
        )
        slice_rows.append(
            f"| {method['loss']} | {label} | {summary['top1_when_best_longest']['mean']:.4f} | "
            f"{summary['top1_when_best_not_longest']['mean']:.4f} | {summary['conditional_top1_gap']['mean']:+.4f} |"
        )
    comparison = result["paired_comparison_bt_vs_full_pl"]
    hierarchical = result["hierarchical_comparison_bt_vs_full_pl"]
    comparison_rows = []
    for key, label in (("top1_accuracy", "Top-1"), ("pairwise_accuracy", "Pairwise"),
                       ("ndcg_at_7", "NDCG@7"),
                       ("reward_length_correlation", "Reward-length r"),
                       ("longest_selected_rate", "Longest selected")):
        item = comparison["delta"][key]
        comparison_rows.append(
            f"| {label} | {item['estimate']:+.4f} | [{item['ci_95'][0]:+.4f}, {item['ci_95'][1]:+.4f}] | "
            f"[{hierarchical['delta'][key]['ci_95'][0]:+.4f}, {hierarchical['delta'][key]['ci_95'][1]:+.4f}] |"
        )
    sensitivity_lines = []
    if split_stability is not None:
        bt_split = next(method for method in split_stability["methods"]
                        if method["loss"] == "pairwise_bt" and not method["odin"])
        original_bt = next(method for method in result["methods"]
                           if method["loss"] == "pairwise_bt" and not method["odin"])
        original_mean = original_bt["summary"]["top1_accuracy"]["mean"]
        optimization_std = original_bt["summary"]["top1_accuracy"]["std"]
        split_mean = bt_split["summary"]["top1_accuracy"]["mean"]
        split_std = bt_split["summary"]["top1_accuracy"]["std_across_splits"]
        sensitivity_lines = [
            "## 数据划分敏感性", "",
            f"原始固定划分的 BT Top-1 为 **{original_mean:.4f}**，高于三个重新划分的均值 "
            f"**{split_mean:.4f}** 共 **{(original_mean - split_mean) * 100:.1f} 个百分点**。",
            f"原始划分上的优化 seed SD 为 **{optimization_std:.4f}**，而跨数据划分 SD 为 "
            f"**{split_std:.4f}**，后者约为前者的 **{split_std / optimization_std:.1f} 倍**。",
            "完整稳定性结果见 `split_stability.md`。",
            "这里仅有三个重新划分且都来自同一个 5,000 组池，因此仍不能替代外部数据复核。", "",
        ]
    odin_lines = []
    if odin_sweep is not None:
        selected = odin_sweep["selection"]["selected"]
        odin_lines = [
            "## ODIN 强度口径", "",
            "主表的双头结果采用主实验正则强度。验证集轻量强度见 `odin_sweep.md`：",
            f"BT={selected['pairwise_bt']}, Top-1 PL={selected['top1_pl']}, Full PL={selected['full_pl']}。",
            "主实验与验证集选参的结果分别报告。", "",
        ]
    return "\n".join([
        "# Nectar 七候选排序与长度偏差实验", "",
        "在同一固定 MiniLM 表示、同一数据划分和同一优化器下，比较 pairwise Bradley–Terry、",
        "只监督第一名的 Top-1 Plackett–Luce，以及使用完整七名次序的 Full PL。",
        "ODIN-Q 表示训练时用质量头与长度头之和拟合排序，评测时只使用质量头。", "",
        "## 数据与设置", "",
        f"- 数据：Nectar 七候选 GPT-4 排序子集（{result['data']['train_n']} / {result['data']['validation_n']} / {result['data']['test_n']}）",
        f"- 编码器：{result['model']['name']}（冻结，{result['model']['embedding_dimension']} 维）",
        f"- 随机种子：{result['training']['seeds']}",
        f"- 运行时间：{result['runtime_seconds']:.1f} 秒（CPU）", "",
        "## 测试集结果", "", metric_note, "",
        "| Loss | Head | Top-1 | Pairwise | NDCG@7 | Reward-length r | Longest selected |",
        "|---|---|---:|---:|---:|---:|---:|", *rows, "",
        "所有均值来自五个随机种子。`Longest selected` 不是质量指标；它只度量模型是否频繁选择组内最长回答。",
        "`Reward-length r` 先在每个 prompt 内中心化，再跨样本计算 Pearson 相关，避免 prompt 间长度差异混入。", "",
        "## 条件切片：长度是否站在标签一边", "",
        f"测试标签中，最佳回答同时为组内最长回答的比例是 **{result['data']['best_is_longest_rate']:.4f}**；",
        f"Wilson 95% CI 为 [{result['data']['best_is_longest_ci_95'][0]:.4f}, {result['data']['best_is_longest_ci_95'][1]:.4f}]。",
        f"随机候选属于最长集合的比例为 {result['data'].get('random_longest_rate', 1 / 7):.4f}。",
        "两项比例衡量长度与标签的关联，识别偏差还需要同内容的对照。", "",
        "| Loss | Head | Top-1：最佳即最长 | Top-1：最佳非最长 | Gap |",
        "|---|---|---:|---:|---:|", *slice_rows, "",
        "该切片比单一相关系数更直接地揭示模型何时表现好，但仍是 observational conditional analysis，",
        "因为两个切片没有随机分配且可能包含不同题型/难度；严格因果结论仍需要长度反事实。", "",
        "## BT vs Full PL：prompt-level 配对 bootstrap", "",
        "下表使用五个 seed 的平均分数，在同一批 1,000 个 prompt 上有放回重采样；差值为 Full PL − BT。", "",
        "| Metric | Delta | Prompt-only 95% CI | Seed + prompt 95% CI |",
        "|---|---:|---:|---:|", *comparison_rows, "",
        "Prompt-only 区间先对五个 seed 的分数求平均，再按 prompt 重采样，只反映测试 prompt 抽样不确定性。",
        "Seed + prompt 区间在每次 bootstrap 中同时有放回重采样五个优化 seed 与 1,000 个 prompt，",
        "因此额外纳入有限优化 seed 带来的方差；两者都不覆盖数据划分方差，后者单独见下一节。", "",
        *sensitivity_lines,
        *odin_lines,
        "## 解释边界", "",
        "这是 CPU 可运行的机制对照：MiniLM 编码器被冻结，只训练线性 reward head。",
        "ODIN 部分是把论文的双头、相关性约束和正交约束推广到 K-wise PL，",
        "不是使用 Vicuna-7B 和 8×A100 的完整论文复现。Nectar 的排序标签来自 GPT-4，",
        "因此指标衡量的是拟合该排序信号的能力，不等同于真实人类偏好。",
        "编码器最多读取 256 token，而长度指标使用完整回答字符数；截断可能改变长回答中的可见信号。",
        "λ=1 是论文强度的直接迁移，不是本模型上的最优值；验证集消融见 `odin_sweep.md`。",
    ])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/nectar/nectar_7way.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("reports/nectar_listwise"))
    parser.add_argument("--cache", type=Path, default=Path("data/embeddings/minilm_nectar_7way.npz"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--model-revision")
    parser.add_argument("--train-size", type=int, default=3000)
    parser.add_argument("--val-size", type=int, default=1000)
    parser.add_argument("--test-size", type=int, default=1000)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--encode-batch-size", type=int, default=64)
    parser.add_argument("--lambda-length", type=float, default=1.0)
    parser.add_argument("--lambda-orthogonal", type=float, default=1.0)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--render-only", action="store_true")
    args = parser.parse_args()
    split_path = args.out / "split_stability.json"
    odin_path = args.out / "odin_sweep.json"
    if args.render_only:
        result = json.loads((args.out / "results.json").read_text(encoding="utf-8"))
        split_result = json.loads(split_path.read_text(encoding="utf-8")) if split_path.exists() else None
        odin_result = json.loads(odin_path.read_text(encoding="utf-8")) if odin_path.exists() else None
        (args.out / "report.md").write_text(
            render_report(result, split_result, odin_result), encoding="utf-8"
        )
        return
    start = time.perf_counter()
    rows = load_rows(args.data)
    splits = split_rows(rows, args.train_size, args.val_size, args.test_size, args.split_seed)
    revision = args.model_revision or (DEFAULT_MODEL_REVISION if args.model == DEFAULT_MODEL else None)

    def make_model():
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(args.model, revision=revision, device="cpu",
                                    local_files_only=args.local_files_only)
        model.max_seq_length = MAX_SEQUENCE_LENGTH
        return model

    arrays = load_or_encode(make_model, splits, args.cache, args.encode_batch_size, args.model, revision)
    train_x, train_lengths = arrays["train"]
    test_x, test_lengths = arrays["test"]

    methods = []
    score_runs = {}
    for kind in LOSSES:
        for odin in (False, True):
            runs = []
            method_scores = []
            for seed in SEEDS:
                trained = train_head(train_x, train_lengths, kind, seed, odin, args.epochs,
                                     args.learning_rate, args.lambda_length,
                                     args.lambda_orthogonal, args.batch_size)
                quality_scores = test_x @ trained["quality"]
                method_scores.append(quality_scores)
                metrics, per_group = group_metrics(quality_scores, test_lengths)
                run = {"seed": seed, "metrics": metrics,
                       "top1_ci_95": bootstrap_ci(per_group["top1"], seed),
                       "final_training_loss": trained["losses"][-1]}
                if odin:
                    total_scores = quality_scores + test_x @ trained["length"]
                    run["training_total_reward_metrics"] = group_metrics(total_scores, test_lengths)[0]
                    run["head_cosine"] = float(np.dot(trained["quality"], trained["length"]) /
                                               (np.linalg.norm(trained["quality"]) * np.linalg.norm(trained["length"]) + 1e-12))
                runs.append(run)
            methods.append({"loss": kind, "odin": odin, "runs": runs, "summary": summarize_runs(runs)})
            score_runs[(kind, odin)] = method_scores
            print(kind, "ODIN" if odin else "single", methods[-1]["summary"]["top1_accuracy"])

    bt_scores = np.mean(score_runs[("pairwise_bt", False)], axis=0)
    full_pl_scores = np.mean(score_runs[("full_pl", False)], axis=0)
    paired_comparison = paired_bootstrap_comparison(bt_scores, full_pl_scores, test_lengths)
    hierarchical_comparison = hierarchical_paired_bootstrap_comparison(
        score_runs[("pairwise_bt", False)], score_runs[("full_pl", False)], test_lengths
    )

    longest = test_lengths == test_lengths.max(axis=1, keepdims=True)
    best_is_longest = longest[:, 0]
    result = {
        "data": {"dataset": "berkeley-nest/Nectar", "candidates_per_prompt": 7,
                 "label_source": "GPT-4 ranking", "train_n": len(splits["train"]),
                 "validation_n": len(splits["validation"]), "test_n": len(splits["test"]),
                 "best_is_longest_rate": float(best_is_longest.mean()),
                 "random_longest_rate": float(longest.mean()),
                 "best_is_longest_ci_95": wilson_interval(int(best_is_longest.sum()), len(best_is_longest))},
        "model": {"name": args.model, "revision": revision, "embedding_dimension": train_x.shape[-1],
                  "encoder_frozen": True, "max_sequence_length": MAX_SEQUENCE_LENGTH},
        "training": {"losses": list(LOSSES), "seeds": list(SEEDS), "epochs": args.epochs,
                     "learning_rate": args.learning_rate, "lambda_length": args.lambda_length,
                     "lambda_orthogonal": args.lambda_orthogonal},
        "metric_version": "expected_score_ties_v1",
        "methods": methods,
        "paired_comparison_bt_vs_full_pl": paired_comparison,
        "hierarchical_comparison_bt_vs_full_pl": hierarchical_comparison,
        "runtime_seconds": time.perf_counter() - start,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    split_result = json.loads(split_path.read_text(encoding="utf-8")) if split_path.exists() else None
    odin_result = json.loads(odin_path.read_text(encoding="utf-8")) if odin_path.exists() else None
    (args.out / "report.md").write_text(
        render_report(result, split_result, odin_result), encoding="utf-8"
    )
    print(f"wrote {args.out / 'results.json'} and {args.out / 'report.md'}")


if __name__ == "__main__":
    main()
