# Nectar 奖励模型的截断审计与 Qwen 训练实验

Nectar 为同一问题提供七个候选回答，标签来自 GPT-4 排序。本报告记录 Qwen2.5-0.5B LoRA 的评测复核、回答 token 预算对照，以及 Qwen2.5-1.5B 全参奖励模型的六种子训练实验。

## Qwen2.5-0.5B LoRA 的截断与平局修复

旧输入规则先拼接问题和回答，再统一截到 256 tokens。验证集的 1,000 道题中，**132 道题的七个候选截断后 token 序列完全相同**。候选又按标签名次存放，旧 Top-1 遇同分取第一项，在这些题上给了满分。新评测在同分项中按均匀打散计算期望 Top-1 和 NDCG@7，两两排名相同计半分。

新输入规则仍使用 256-token 总上限。对过长的 prompt 保留末尾，给回答预留 128 tokens。完全相同的候选题数从 **132 → 0**，至少一对候选相同的题数从 **212 → 86**。下表采用两个输入版本都保存了验证分数的三个匹配训练种子，在 375 个优化步后对种子等权平均。

| 损失 | 旧规则原 Top-1 | 旧规则期望 Top-1 | 新规则期望 Top-1 |
|---|---:|---:|---:|
| Bradley–Terry | 47.10% | 35.56% | 39.84% |
| Full Plackett–Luce | 46.73% | 35.18% | 39.39% |

## 修正输入后比较 Full PL 和 BT

固定划分 3,000 / 1,000 / 1,000，训练种子 11、23、37、51，验证集 1,000 题。下表为 375 步，差值为 Full PL 减 BT，区间同时重采样配对种子与共享验证题目。

| 指标 | BT | Full PL | 差值与 95% 区间 |
|---|---:|---:|---:|
| 期望 Top-1 | 39.54% | 38.84% | −0.71 pp [−2.18, +0.80] |
| 期望 NDCG@7 | 0.8194 | 0.8176 | −0.0019 [−0.0057, +0.0018] |
| Pairwise | 73.50% | 73.36% | −0.14 pp [−0.51, +0.19] |
| 逐题奖励–长度相关 | 0.6551 | 0.6309 | −0.0242 [−0.0345, −0.0142] |

逐题相关先在同一问题的七个候选之间计算 Pearson，再对题目等权平均。四个种子的相关均下降，种子级精确双侧符号检验 p=0.125。相关差异描述当前验证条件，排序质量的等价性与实际冗余偏好仍需独立检验。不同输入策略下的长度分数均以完整回答字符数计算，因此需要结合可见内容和输入碰撞来解释。

## Qwen2.5-1.5B 全参奖励模型

采用 BT 排序损失、8-bit AdamW、学习率 1e-5，单个优化步处理 8 个问题组，由 4 次大小为 2 的前向与梯度累积组成。每个种子从 3,000 组候选训练池抽取 320 组做 40 步训练，输入上限 1,024，长问题至少为较长回答保留约 512 tokens。评测使用同一批 1,000 个验证问题，种子为 11–16，基线是预训练骨干加随机初始化标量奖励头。试跑选择步数时使用了同一验证切分内的前 300 题。

试跑在第 40 步的期望 Top-1 为 42.67%，第 60 步为 41.11%，同一期间 pairwise 从 74.76% 升到 75.33%。40 步作为后续比较的固定配置，两个指标对步数的响应有所不同。

| 指标 | 基线均值 | 微调后均值 | 差值 | 同向种子 |
|---|---:|---:|---:|---:|
| Pairwise | 51.92% | 72.66% | +20.75 pp | 6/6 |
| 期望 Top-1 | 14.74% | 36.59% | +21.85 pp | 6/6 |
| 逐题奖励–可见长度相关 | 0.0186 | 0.5651 | +0.5465 | 6/6 |
| 组内汇总奖励–可见长度相关 | −0.0074 | 0.4485 | +0.4559 | 6/6 |

逐指标精确双侧符号检验 p=0.03125，检验单位为训练种子。六次训练在相同验证集上的排序质量均提高，同时奖励与保留的回答 token 长度关联增强。这些结果仅覆盖所用数据划分和训练配置。1.5B 归档只保留了逐种子汇总，后续运行入口会保存逐题分数。历史名为 `between_r` 的指标按真实名次列中心化，未作为组间相关报告。0.5B LoRA 与 1.5B 全参的配置差异较多，模型容量的单独影响仍需控制变量。

## 冗余追加探针

在 200 条选定回答上追加一段原文中的句子，BT 和 Full PL 的平均奖励变化分别为 **−0.5042** 和 **−0.4622**，加分率分别为 **6%** 和 **5%**。补充的填充文本与重复文本按字符数匹配，同时改变了词元分布与自然度。两模型的大多数这类修改都受到扣分，方法之间的差异还缺逐条配对分数和独立复核。

## 结果与运行入口

- [LoRA 分种子与阶段结果](qwen_lora_results.json)
- [1.5B 六种子结果](qwen_15b_results.json)
- [冗余追加探针汇总](repetition_probe_results.json)
- [LoRA 实验入口](../../nectar_gpu.py)及[回答预算复跑](../../nectar_answer_budget_study.py)
- [1.5B 全参训练入口](../../nectar_qwen_full.py)
- [逐题归档复评分](../../nectar_review_corrected.py)及[配对对照](../../nectar_compare_answer_budget.py)
- [截断核对](../../nectar_truncation_audit.py)及[冗余探针](../../nectar_repetition_probe.py)

在 CUDA 环境中安装适配本机驱动的 PyTorch，然后运行以下命令。项目的 [Nectar 数据准备脚本](../../prepare_nectar.py) 生成默认子集，回答预算实验会校验子集哈希。

```bash
python -m pip install -r requirements-nectar-gpu.txt
python prepare_nectar.py
python nectar_answer_budget_study.py --out data/runs/nectar_answer_budget
```

如需复跑旧输入规则，可用下列命令跑一个匹配种子。复核主表时，对种子 23、37、51 和 BT、Full PL 两个损失分别运行，再用逐题分数做配对分析。

```bash
python nectar_gpu.py --revision 7ae557604adf67be50417f59c2c2f167def9a775 --seed 23 --loss pairwise_bt --attention sdpa --max-steps 375 --eval validation --full-validation --out data/runs/legacy/seed23/pairwise_bt
```

1.5B 全参入口使用独立环境，依赖支持 `dtype` 加载参数的 Transformers 和支持 CUDA 的 bitsandbytes。可先用一个种子检查环境，再用新的输出目录运行六个种子。历史 1.5B 记录未固定模型 revision。新跑建议传入明确的 Hugging Face revision 并保存运行配置。

```bash
python -m pip install "transformers>=4.56,<6" bitsandbytes numpy
python nectar_qwen_full.py --seeds 11 --out data/runs/nectar_qwen_full_seed11
python nectar_qwen_full.py --out data/runs/nectar_qwen_full_six_seeds
```
