# Reward Length Bias：真实偏好数据上的奖励模型诊断

这个项目研究后训练中的一个问题。**奖励模型会不会把“回答更长”误当成“回答更好”？**
实验覆盖 HH-RLHF 二元偏好和 Nectar 七候选排序，并比较 Bradley–Terry、Top-1
Plackett–Luce、Full Plackett–Luce，以及推广到 K-wise 排序的 ODIN 双头去偏方法。

我们在 Anthropic HH-RLHF `helpful-base` 上比较 TF-IDF 线性奖励模型与冻结的 MiniLM 编码器，并显式把长度系数设为负、零、正值。主要实验结果如下。

- TF-IDF 内容模型测试准确率为 **60.32%**（bootstrap 95% CI `[58.24%, 62.26%]`）。验证集选择 `alpha=+0.25` 后增加 1.10 个百分点，但配对区间 `[-0.59, 2.68]` 个百分点包含 0，不能宣称收益显著。
- 冻结 MiniLM + 线性奖励头达到 **62.23%**；相对 TF-IDF 高 1.91 个百分点，但配对区间 `[-0.34, 4.23]` 个百分点、McNemar `p=0.079`，同样没有越过常用 0.05 显著性阈值。
- 不显式输入长度并不等于没有长度偏差：MiniLM 在 chosen 更长/更短切片上的准确率为 82.52%/31.98%。加入正长度权重会进一步放大差距；负权重会把偏差翻向另一侧，并损害总准确率。
- 平衡重采样降低了学到的长度系数，但没有消除切片差距。因此本项目的结论是“量化、诊断并比较缓解手段”，不是“解决了长度偏差”。
- Nectar 冻结 MiniLM 实验比较 BT、Top-1 PL、Full PL 和 ODIN。历史发布的 BT 单头 Top-1 为 **38.90%**，使用缓存嵌入重新训练并采用平局感知计分后为 **27.74%**。BT 的轻量 ODIN 在固定测试切分上把组内长度相关降低 **0.0631**，配对 NDCG 差的 95% CI 为 **[−0.0100, +0.0029]**。强正则降低长度相关，同时也降低排序质量。[MiniLM 测试结果](reports/nectar_listwise/report.md) · [ODIN 消融](reports/nectar_listwise/odin_sweep.md)
- Qwen2.5-0.5B LoRA 复核定位到 256-token 截断后的全同输入和旧 Top-1 的首位置平局误计。保留回答预算后，全同题由 **132/1,000 降到 0**，三组匹配种子下 BT 的期望 Top-1 从 **35.56% 到 39.84%**。
- Qwen2.5-1.5B 全参训练在同一验证集上六个种子的排序准确率均提高，平均 pairwise **51.92% → 72.66%**。组内奖励–可见长度相关也上升，**−0.0074 → +0.4485**。训练与验证细节见 [Qwen 实验报告](reports/nectar_gpu/report.md)。

HH-RLHF 使用 8,000 / 2,000 / 2,354 个训练、验证、测试偏好对。Nectar 使用 3,000 / 1,000 / 1,000 个七候选问题组。Nectar 标签来自 GPT-4，长度关联、排序准确率和对无信息扩写的偏好分别评估。

> MiniLM 实验冻结编码器，仅训练 384 维线性奖励头。Qwen GPU 实验另外提供 0.5B LoRA 和 1.5B 全参训练对照。

## 一键复现

基础 TF-IDF 实验只需 NumPy：

```bash
python -m pip install -r requirements.txt
python run_pipeline.py
```

Transformer 对照需要 Python 3.11、PyTorch 和 Sentence Transformers：

```bash
python -m pip install -r requirements-transformer.txt
python run_transformer_pipeline.py
python compare_models.py
```

Nectar 七候选实验会通过 Hugging Face 官方 rows API 抽取固定 5,000 组样本，
编码 35,000 个回答并缓存嵌入；CPU 首次运行约 20 分钟：

```bash
python run_nectar_pipeline.py
```

在 Windows PowerShell 中，若 Transformers 误加载 TensorFlow，可显式关闭 TensorFlow 后端：

```powershell
$env:USE_TF='0'
python run_transformer_pipeline.py
python compare_models.py
```

首次运行会下载数据和 MiniLM。缓存放在 `data/`。Nectar 嵌入缓存使用数据划分、编码器和 revision 校验，首次升级会重新生成旧格式缓存。

## 结果与代码入口

| 内容 | 文件 |
|---|---|
| TF-IDF、MLP、长度扫描与重采样报告 | [`reports/hh_rlhf/report.md`](reports/hh_rlhf/report.md) |
| MiniLM 奖励头报告 | [`reports/transformer/report.md`](reports/transformer/report.md) |
| 两个模型的配对显著性比较 | [`reports/model_comparison/report.md`](reports/model_comparison/report.md) |
| Nectar BT / Top-1 PL / Full PL 主结果 | [`reports/nectar_listwise/report.md`](reports/nectar_listwise/report.md) |
| ODIN × PL 验证集 λ 消融 | [`reports/nectar_listwise/odin_sweep.md`](reports/nectar_listwise/odin_sweep.md) |
| 三个数据划分的稳定性复核 | [`reports/nectar_listwise/split_stability.md`](reports/nectar_listwise/split_stability.md) |
| Qwen 0.5B LoRA 与 1.5B 全参报告 | [`reports/nectar_gpu/report.md`](reports/nectar_gpu/report.md) |
| Top-1、NDCG 与长度指标 | [`nectar_metrics.py`](nectar_metrics.py) |
| 基础实验主程序 | [`real_data_experiment.py`](real_data_experiment.py) |
| Transformer 主程序 | [`transformer_experiment.py`](transformer_experiment.py) |
| Nectar 数据准备与哈希 | [`prepare_nectar.py`](prepare_nectar.py) |
| K-wise 损失与 ODIN 双头 | [`nectar_listwise_experiment.py`](nectar_listwise_experiment.py) |
| 多数据划分稳定性实验 | [`nectar_split_stability.py`](nectar_split_stability.py) |

核心评分形式为 `margin = r(chosen) - r(rejected)`，训练目标是 Bradley-Terry pairwise loss：

```text
L = log(1 + exp(-margin))
```

`margin > 0` 表示模型把人类偏好的回答排在前面。长度干预使用：

```text
adjusted_margin = content_margin + alpha * normalized_length_difference
```

`alpha < 0` 惩罚更长回答，`alpha = 0` 是内容模型，`alpha > 0` 奖励更长回答。

七候选实验中，候选已按最好到最差排列。Top-1 PL 只监督第一名：

```text
L_top1 = -s_1 + log sum_j exp(s_j)
```

Full PL 对余下列表逐项建模，BT 则把七名次序展开为 21 个二元约束。ODIN 训练时使用
`r_Q + r_L` 拟合上述排序目标，同时让质量头 `r_Q` 与长度低相关、两个头近似正交；
最终只用 `r_Q` 评分。

## 数据与可复现性

二元数据来自论文 [Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback](https://arxiv.org/abs/2204.05862) 发布的 [Anthropic HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf)。七候选数据来自 [Nectar](https://huggingface.co/datasets/berkeley-nest/Nectar)，K-wise MLE 对照参考 [Starling](https://proceedings.colm.cc/paper_files/paper/2024/hash/24a2b1e2d4c3b20f09eb006d3d610777-Abstract-Conference.html)，双头解耦参考 [ODIN](https://proceedings.mlr.press/v235/chen24bn.html) 及其[官方代码](https://github.com/lichang-chen/odin)。流水线固定数据划分；验证集只用于选择超参数，测试集只做最终报告。

```bash
python -m pytest
python -B run.py
```

CI 运行单元测试和无需网络的合成实验。完整实验所需配置、运行脚本及数值汇总见各实验报告。

## 仓库结构

```text
prepare_hh_rlhf.py          下载并校验真实数据
real_data_experiment.py     TF-IDF/MLP/长度干预/统计评测
transformer_experiment.py   冻结 MiniLM + pairwise 奖励头
compare_models.py           配对 bootstrap 与 McNemar 检验
run_pipeline.py             基础流水线入口
run_transformer_pipeline.py Transformer 流水线入口
prepare_nectar.py           固定抽取并校验 Nectar 七候选数据
nectar_listwise_experiment.py BT/Top-1 PL/Full PL 与 ODIN-Q
odin_pl_sweep.py            验证集正则扫描与测试集复核
nectar_split_stability.py   三个数据划分 × 三个优化 seed
run_nectar_pipeline.py      Nectar 一键流水线
tests/                      单元测试
reports/                    可复现结果与图表
run.py                      早期 micrograd 合成机制实验
```

## 代码来源与许可

本项目实验代码使用 MIT License。`micrograd/` 是 Andrej Karpathy 的 micrograd 快照（版本 `7bc720e`），其原始许可单独保存在 [`MICROGRAD-LICENSE.txt`](MICROGRAD-LICENSE.txt)。
