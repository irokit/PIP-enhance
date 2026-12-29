> **历史研究报告（2026-12-21）**：记录早期 `pipbench` 统一基准与多攻击联合训练等探索性结果，部分内容与当前最终论文不一致；最终定稿以 `IEEEtran中文模板/conference_041818.pdf` 为准。

# C3D / pipbench 项目研究报告：LVLM 对抗样本检测的基准、机制审计与工程化

> 版本：2026-12-19  
> 适用目标：算法岗简历项目 / 面试讲述 / 后续论文选题判断  
> 范围：`/home/u2026111793/C3D` 下 `pip/` 预实验与 `pipbench/` 统一基准的全部已完成结果  
> 重要定位：**PIP 是原始论文方法，不是本项目提出的算法**。本项目的产出是统一评测平台、复现与扩展实验、两个 baseline、机制审计与诚实的负面结论。

---

## 0. 一页摘要（先读这里）

### 0.1 我们做了什么

1. 复现 PIP 检测流程，在同一 LVLM（InstructBLIP Vicuna-7B）上系统比较 7 类检测特征：PIP Attention、Visual Hidden（Q-Former query）、Last Token Hidden、Attention+Visual、Attention+LastToken、Hidden Fusion、All Fusion。
2. 把样本量从 500 扩展到 5000，补齐跨攻击（PGD/CW/AutoAttack/UAP/APGD-CE/APGD-DLR/FAB）、低基础率精确率、误报样本、漏检样本、指标选择与阈值实验。
3. 做了两轮机制分析：表征来源与 CKA 相似性、Q-Former visual query 的 activation patching 因果干预。
4. 做了白盒自适应攻击的系统网格（4 个目标 × 3 个 ε × 3 个 λ = 36 配置，200 图/配置）以及随机 probe、输入变换等防御尝试。
5. 工程化为 `pipbench`：统一 CLI、统一配置、统一指标、自动汇总表、自动图表、README 与冒烟测试；新增 NEARSIDE 单方向检测基线与 QAVA-like Q-Former 瓶颈攻击实现。

### 0.2 核心结论

| 问题 | 结论 |
|---|---|
| Hidden 是否提供 PIP Attention 之外的信息？ | 同攻击下增益极小（AUROC 差约 0.003）；跨攻击下融合有轻微收益，但不足以单独支撑复杂检测器。 |
| PIP 检测到的到底是什么？ | Attention 异常主要是 Q-Former visual query 的下游投影；因果 patching 中 attention margin 的恢复率/诱发率均为 1.000。 |
| 低基础率下误报是否严重？ | 是。clean:adv=10:1 时，最难设置 CW→PGD 的 Last Token Hidden 精确率仅 0.471，误报占告警 52.9%。 |
| UAP 上 TPR 低能否修复？ | 多 probe “任一报警”把 TPR 从 0.525 提到 0.624；多攻击联合训练把 UAP AUROC 从 0.9433 提到 0.9805。 |
| 白盒自适应攻击是否有效？ | 非常有效。目标 detector 的 AUROC 被压到 0.15–0.53；PIP attention 在 λ=5 时约 0.32–0.36，且 evasion 率约 53%–57%。 |
| “攻击子空间覆盖度”能作为原创方法吗？ | 不能单独作为独立贡献；控制扰动范数乘积后相关从 0.712 降到 0.106（p=0.583），被范数混淆。 |
| 是否够发一篇顶会？ | 现有结果不足以支撑“原创检测方法”论文；可支撑一个高质量的算法岗简历项目，核心卖点是评测平台 + 机制审计 + 负面结论。 |

### 0.3 项目一句话（简历用）

> 构建 LVLM 对抗检测统一基准 `pipbench`，复现 PIP 与 6 类特征检测器，覆盖 7 种攻击与 36 组 detector-aware 白盒攻击；实现 NEARSIDE 与 QAVA-like 两个 baseline，并通过 Q-Former query 因果干预发现 detector 的 attention margin 完全由上游 query token 决定，揭示 probe-based 检测器在自适应威胁模型下的可信边界。

### 0.4 自动生成图表

![跨攻击检测 AUROC](pipbench/figures/detection_auroc_by_attack.png)

![自适应攻击下的检测崩溃与 evasion](pipbench/figures/adaptive_evasion.png)

![Q-Former 因果中介结果](pipbench/figures/causal_patching.png)

---

## 1. 项目定位与问题定义

### 1.1 不是“我的检测器”，而是“我的审计与基准”

PIP（Detecting Adversarial Examples in LVLMs via Attention Patterns of Irrelevant Probe Questions）是已有论文方法。本项目的贡献边界必须说清：

- **复现对象**：PIP 原文方法及其 attention 特征。
- **扩展对象**：Visual Hidden、Last Token Hidden、多种融合、多攻击、多 probe、低基础率、误报/漏报分析。
- **新增工程**：统一 benchmark、统一指标、CLI、自动报告、baseline、因果审计脚本。
- **新增科学问题**：PIP 这类 probe-based detector 的信号到底来自哪里？它在知道检测器的白盒攻击下还剩多少可信度？

因此，简历上不应写“提出新方法超越 PIP”，而应写“构建评测与审计平台，系统刻画 PIP 类检测器的有效性与脆弱边界”。

### 1.2 研究问题清单

| 编号 | 问题 | 实验结果位置 |
|---|---|---|
| Q1 | Hidden States 是否提供 PIP Attention 之外的检测信息？ | 第 4.1–4.3 节 |
| Q2 | 低基础率下误报有多严重，误报样本有没有结构性异常？ | 第 4.4–4.5 节 |
| Q3 | PIP 漏检但 Hidden 检出的样本，是否只是扰动更弱？ | 第 4.5–4.6 节 |
| Q4 | 对抗扰动首先改变 Q-Former query 还是 LLM 读取？ | 第 4.7 节 |
| Q5 | detector-aware 攻击能否系统性绕过？ | 第 4.9 节 |
| Q6 | attention 异常是否由 Q-Former query 因果决定？ | 第 4.8 节 |
| Q7 | 攻击子空间覆盖度能否预测跨攻击难度并指导训练攻击选择？ | 第 4.10 节 |
| Q8 | 简单 baseline 与 query-agnostic 攻击的对照表现如何？ | 第 4.11 节 |

---

## 2. 工程平台：pipbench

### 2.1 目录结构

```
pipbench/
├── cli.py                  # 统一 CLI：report / eval / attack / audit / smoke
├── configs/default.yaml    # 统一实验配置
├── scripts/
│   ├── common.py           # 特征读取、指标计算
│   ├── eval_svm.py         # 跨攻击统一 SVM 评测
│   ├── nearside.py         # NEARSIDE 单攻击方向 baseline
│   ├── qava_attack.py      # QAVA-like Q-Former 瓶颈攻击
│   ├── run_attacks.py      # adaptive / qava 攻击 adapter
│   ├── run_audit.py        # 因果 patching adapter
│   ├── make_report.py      # 表格与图表自动汇总
│   └── smoke.py            # CPU 冒烟测试
├── results/                # 统一结果表与 JSON
├── figures/                # 自动生成的图表
└── reports/                # Markdown 摘要报告
```

### 2.2 统一指标

所有检测评测统一输出：

- AUROC：随机正负配对中 adv 分数高于 clean 的概率。
- AUCPR / Average Precision：低基础率下更敏感的排序指标。
- TPR@1%FPR：固定极低误报时的召回。
- FPR@95%TPR：固定高召回时的误报。
- TPR/FPR@threshold：验证集选阈值后的部署指标。
- Precision@10:1：`TPR / (TPR + 10 × FPR)`，对应 clean:adv = 10:1 的低基础率场景。
- ASR：攻击是否改变 VQA 答案。
- Evasion：攻击成功且 detector 判为正常的比例。

**阈值纪律**：除特别说明外，阈值只在训练攻击的 validation split 上选取，测试攻击不参与调参。注意不同实验使用过 `tpr95` 和 `f1opt` 两种校准规则，比较 TPR/FPR 时必须看阈值列。

### 2.3 关键命令

```bash
cd /home/u2026111793/C3D

# 汇总已有结果 + 生成图表
.venv/bin/python -m pipbench.cli report

# 统一跨攻击评测（PGD/CW/AutoAttack/UAP）
OMP_NUM_THREADS=6 .venv/bin/python -m pipbench.cli eval

# NEARSIDE baseline（可选 --block pip_attention / visual_hidden / last_token_hidden）
OMP_NUM_THREADS=6 .venv/bin/python -m pipbench.scripts.nearside \
  --block last_token_hidden --out pipbench/results/nearside.json

# QAVA-like bottleneck attack（24GB 显卡需 bf16 + expandable_segments）
PIP_DTYPE=bf16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python -m pipbench.cli attack --kind qava --limit 20 --steps 20 \
  --out-dir pipbench/results/qava_attack_smoke

# detector-aware adaptive attack
.venv/bin/python -m pipbench.cli attack --kind adaptive --limit 20 \
  --eps255 8 --steps 10 --mode pip_attention --lam 1 \
  --out-dir pipbench/results/adaptive_smoke

# CPU 冒烟测试
.venv/bin/python -m pipbench.cli smoke
```

### 2.4 自动产物

| 产物 | 路径 |
|---|---|
| 统一检测表 | `pipbench/results/standard_detection.csv` |
| NEARSIDE 表 | `pipbench/results/nearside_baseline.csv` |
| 自适应攻击表 | `pipbench/results/adaptive_attack.csv` |
| 因果 patching 表 | `pipbench/results/causal_patching.csv` |
| 全部长表 | `pipbench/results/all_results_long.csv` |
| 自动摘要 | `pipbench/reports/summary.md` |
| 图表 | `pipbench/figures/*.png` |

---

## 3. 实验设置

### 3.1 模型与特征位置

目标模型：InstructBLIP Vicuna-7B，结构为 `ViT → Q-Former → Vicuna-7B`，bf16 加载。

检测使用**无关 probe question**（默认 `Is there a clock?`）的前向结果，特征来自：

| 特征 | 位置 | 维度 |
|---|---|---|
| `pip_attention` | 第一个生成 token 的 cross/causal attention，前 32 个视觉 query token | 32 层 × 32 头 × 32 token |
| `visual_hidden` | Q-Former 输出的前 32 个 visual query token 的 mean pooling | 768 |
| `last_token_hidden` | LLM decoder 最后一层最后一个 token | 4096 |
| `All_fusion` | 上述三类特征拼接 | — |

### 3.2 数据与划分

| 阶段 | 设置 |
|---|---|
| 小样本预实验 | 500 图，train/val/test = 300/100/100 |
| 大样本复核 | 5000 图，train/val/test = 3000/1000/1000 |
| 大样本测试 | 1000 clean + 1000 adv = 2000 样本 |
| 新攻击评测 | 974 对公共测试图（PGD/CW/AutoAttack/UAP 共有） |
| 自适应攻击 | 200 张测试图 |
| 因果 patching | 100 对 clean/adaptive-adv（范数匹配对照 50 对） |
| 划分纪律 | 按 COCO image ID 分组，clean/adv 同图不跨 split |

### 3.3 攻击配置

| 攻击 | 配置 |
|---|---|
| PGD | ε=8/255，step=2/255，8 步，优化 VQA generation loss |
| CW | 12 次迭代，Adam 优化 perturbation，L2 惩罚 |
| AutoAttack | APGD-CE + APGD-DLR + FAB 集成 |
| UAP | 共享通用扰动 |
| APGD-CE / APGD-DLR / FAB | 10–20 步，补充攻击池 |
| Adaptive PGD | `L = L_vlm - λ · D(x)`，D 为 detector margin；ε∈{4,8,12}/255，λ∈{0,1,5}，10 步 |

攻击成功率不是检测 AUROC：PGD 大样本 ASR 约 45.4%，CW 约 24.0%；检测任务识别的是扰动痕迹，因此 AUROC 可高于 ASR 所暗示的水平。

### 3.4 检测器

统一使用 `StandardScaler + PCA(256) + LinearSVC(C=10)`。NEARSIDE baseline 不使用 PCA/SVM，只使用单个攻击方向投影。

---

## 4. 完整实验结果

### 4.1 小样本同攻击：PIP → PGD（500 图）

| 方法 | AUROC | TPR@1%FPR | FPR@95%TPR | ΔAUROC vs PIP |
|---|---:|---:|---:|---:|
| PIP Attention | 0.9989 | 1.00 | 0.01 | — |
| Visual Hidden | 0.9962 | 0.91 | 0.02 | -0.0027 |
| Last Token Hidden | 0.9898 | 0.89 | 0.08 | -0.0091 |
| Attention + Visual | 0.9991 | 1.00 | 0.01 | +0.0002 |
| Attention + LastToken | 0.9990 | 1.00 | 0.01 | +0.0001 |
| Hidden Fusion | 0.9970 | 0.97 | 0.01 | -0.0019 |
| All Fusion | 0.9990 | 1.00 | 0.01 | +0.0001 |

Hidden-only 与 PIP Attention 的分数 Spearman 约 0.89–0.91，融合方法与 PIP 的 Spearman 达 0.996–0.9995。说明在主流的 PGD 攻击上，PIP Attention 已接近饱和，Hidden 没有提供实质新信息。

### 4.2 小样本跨攻击（500 图）

| 设置 | 方法 | AUROC | TPR@1%FPR | FPR@95%TPR |
|---|---|---:|---:|---:|
| PGD → CW | PIP Attention | 0.9773 | 0.85 | 0.11 |
| PGD → CW | Visual Hidden | 0.9660 | 0.74 | 0.23 |
| PGD → CW | All Fusion | 0.9774 | 0.85 | 0.08 |
| CW → PGD | PIP Attention | 0.9960 | 0.93 | 0.02 |
| CW → PGD | Visual Hidden | 0.9862 | 0.88 | 0.08 |
| CW → PGD | Last Token Hidden | 0.9543 | 0.77 | 0.23 |
| CW → PGD | All Fusion | 0.9976 | 0.96 | 0.00 |

PGD→CW 更难；CW→PGD 更容易，且增益主要来自 Attention 与 Hidden 的组合，而不是 Hidden 单独变强。

### 4.3 大样本复核（5000 图）

**同攻击 PGD → PGD**（2000 测试样本）：

| 方法 | AUROC | TPR@1%FPR | FPR@95%TPR | FPR@thr |
|---|---:|---:|---:|---:|
| PIP Attention | 0.9922 | 0.8980 | 0.0240 | 0.0280 |
| Visual Hidden | 0.9954 | 0.9140 | 0.0270 | 0.0300 |
| Last Token Hidden | 0.9926 | 0.9080 | 0.0240 | 0.0260 |
| Attention + Visual | 0.9930 | 0.9070 | 0.0260 | 0.0290 |
| Attention + LastToken | 0.9932 | 0.9220 | 0.0270 | 0.0290 |
| Hidden Fusion | 0.9938 | 0.9120 | 0.0330 | 0.0360 |
| All Fusion | 0.9935 | 0.9260 | 0.0220 | 0.0220 |

小样本高估了 PIP Attention（0.9989 → 0.9922）。大样本下 Visual Hidden 略高，但差距仍只有约 0.003 量级。

**跨攻击（5000 图）**：

| 设置 | 方法 | AUROC |
|---|---|---:|
| PGD → CW | PIP Attention | 0.9666 |
| PGD → CW | Visual Hidden | 0.9524 |
| PGD → CW | All Fusion | 0.9643 |
| CW → PGD | PIP Attention | 0.9913 |
| CW → PGD | Visual Hidden | 0.9931 |
| CW → PGD | Last Token Hidden | 0.9811 |
| CW → PGD | All Fusion | 0.9915 |

PGD→CW 仍是最难设置，PIP Attention 是最强单特征；CW→PGD 中 Visual Hidden 略高。

### 4.4 低基础率精确率（clean:adv = 10:1）

阈值在验证集按目标 TPR=95% 选取，`Precision@10:1 = TPR/(TPR + 10·FPR)`。

| 设置 | 方法 | FPR | Recall | Precision@10:1 | 误报占告警 |
|---|---|---:|---:|---:|---:|
| PGD→PGD | PIP Attention | 0.027 | 0.945 | 0.778 | 22.2% |
| PGD→PGD | Last Token Hidden | 0.021 | 0.941 | 0.818 | 18.2% |
| PGD→PGD | All Fusion | 0.025 | 0.958 | 0.793 | 20.7% |
| PGD→CW | PIP Attention | 0.022 | 0.943 | 0.811 | 18.9% |
| PGD→CW | All Fusion | 0.025 | 0.960 | 0.793 | 20.7% |
| CW→PGD | PIP Attention | 0.045 | 0.931 | 0.674 | 32.6% |
| CW→PGD | Visual Hidden | 0.061 | 0.914 | 0.600 | 40.0% |
| CW→PGD | Last Token Hidden | 0.104 | 0.926 | 0.471 | 52.9% |
| CW→PGD | All Fusion | 0.037 | 0.933 | 0.716 | 28.4% |

结论：低基础率问题在所有方法上都存在。PIP 原文所述“误报占告警一半”在 CW→PGD 的 Last Token Hidden 上确实复现（52.9%），但 PIP Attention 相对稳健。Attention 类融合方法的精确率优于 Hidden-only。

### 4.5 误报样本分析（5000 图）

测试集 1000 clean + 1000 adv，统计被判为 adv 的 clean 图像：

| 设置 | PIP Attention FP | Visual Hidden FP | Last Token Hidden FP | All Fusion FP |
|---|---:|---:|---:|---:|
| PGD→PGD | 16 | 11 | 11 | 13 |
| PGD→CW | 21 | 29 | 45 | 17 |
| CW→PGD | 12 | 10 | 11 | 13 |

被误报 clean 图的 attention map 与真阴性 clean 图相比：

- 全局平均绝对差异仅 0.0006–0.0008；
- Top-50 位置差异 0.025–0.045；
- 注意力熵的 Mann-Whitney 检验多数不显著（p≈0.26–0.89）。

结论：误报样本没有稳定的结构性 attention 异常，更像是分数分布边界问题。降低误报需要复核机制或重新校准阈值，而不是寻找“误报专用 attention 形状”。

### 4.6 漏检样本分析：Attention 正常但 Hidden 异常

在 1000 测试对抗图像上定义 `PIP FN / Hidden TP`（Hidden 补救）与 `Both detect` 两组：

| 设置 | PIP 漏检 | Hidden 补救 | 补救率 |
|---|---:|---:|---:|
| PGD→PGD | 27/500 | 17/500 | 63.0% |
| PGD→CW | 37/500 | 10/500 | 27.0% |
| CW→PGD | 29/500 | 20/500 | 69.0% |

被 Hidden 补救的样本，其 attention map 与均检出样本几乎一致（全局平均绝对差异 0.0006–0.0010，注意力熵 MWU p=0.72–0.99，最大层间 Cohen's d≤0.052）。

攻击属性对照：

| 设置 | 指标 | 漏检组 | 均检出组 | MWU p |
|---|---|---:|---:|---:|
| PGD→PGD | L2 | 7.368 | 7.348 | 0.580 |
| PGD→PGD | L∞ | 0.03529 | 0.03524 | 0.465 |
| PGD→PGD | 损失上升 | 0.879 | 0.762 | 0.298 |
| PGD→CW | L0 比例 | 0.9669 | 0.9521 | 0.017 |
| CW→PGD | L2 | 6.869 | 6.630 | 0.345 |

除 PGD→CW 的小幅 L0 差异外，漏检不能由更弱扰动或更少迭代解释，更可能是扰动方向与探针 attention 模式偶然不对齐。

### 4.7 指标与阈值选择

比较 AUCPR、max F1@10:1、F0.5@10:1、F2@10:1、Youden's J。

| 设置 | AUCPR 最优 | 测试 F1@10:1 最优 |
|---|---|---|
| PGD→PGD | Hidden Fusion 0.9944 | Visual Hidden 0.9120 |
| PGD→CW | Attention + Visual 0.9934 | Attention + LastToken 0.8975 |
| CW→PGD | All Fusion 0.9947 | Hidden Fusion 0.9220 |

F1@10:1 最优阈值把 FPR 压到 0.3%–0.9%，代价是召回降到 0.86–0.90；相比固定 TPR=95% 的 2%–10% FPR 明显更实用。

**建议**：用 AUCPR 选方法，用验证集 Fβ（默认 F1@10:1）选阈值。若业务重视低误报用 F0.5，重视漏报用 F2。

### 4.8 AutoAttack 与 UAP 泛化

以下表格使用 **F1-opt 阈值**（与第 4.3 的 tpr95 校准不同），974 对测试图：

| 攻击 | 最佳方法 | AUROC | TPR | FPR | Precision@10:1 | F1@10:1 |
|---|---|---:|---:|---:|---:|---:|
| AutoAttack | Visual Hidden | 0.9978 | 0.9559 | 0.0072 | 0.9301 | 0.9428 |
| AutoAttack | PIP Attention | 0.9953 | 0.9353 | 0.0082 | 0.9193 | 0.9272 |
| UAP | All Fusion | 0.9497 | 0.4589 | 0.0072 | 0.8646 | 0.5996 |
| UAP | Attention + LastToken | 0.9471 | 0.4990 | 0.0082 | 0.8587 | 0.6312 |
| UAP | PIP Attention | 0.9432 | 0.4836 | 0.0082 | 0.8548 | 0.6177 |

统一 `pipbench` 评测使用 tpr95 阈值时的 UAP 数字：PIP Attention AUROC 0.9433、TPR@1%FPR 0.522、TPR@thr 0.649、FPR@thr 0.026。两套数字不矛盾，只是阈值与指标口径不同。

结论：AutoAttack 上所有方法 AUROC≥0.995，泛化良好；UAP 是最难攻击，TPR 明显不足，是改进的合理切入点。

### 4.9 表征来源与 CKA

200 组 clean/adv 图像对，比较 clean→adv 变化的绝对量与相对量：

| 表征位置 | 平均 ‖Δ‖ | 平均相对变化 ‖Δ‖/‖clean‖ |
|---|---:|---:|
| Q-Former visual query hidden | 3.388 | 39.5% |
| LLM last-token hidden | 13.414 | 12.0% |
| PIP Attention | 15.683 | 11.0% |

绝对变化在 Attention/LLM 上最大，但归一化后 Q-Former query 的相对变化最大（39.5%）。说明扰动首先强烈改变 Q-Former 视觉 query，下游 LLM/Attention 的绝对变化部分来自高维尺度放大。

线性 CKA（对逐样本 Δ 展平后计算）：

| CKA 组合 | 值 |
|---|---:|
| ΔQ vs ΔL | 0.585 |
| ΔA vs ΔL | 0.509 |
| ΔA vs ΔQ | 0.691 |
| Spearman(相对变化 Q, L) | 0.799 |

Attention 与 Q-Former 的变化更相似，LLM last-token 与 Attention 最不相似。两类表征携带互补信息，而不是同一信号重复投影。

### 4.10 Q-Former 因果 patching（机制核心）

对 100 对 clean/adaptive-adv 图像，缓存 32 个 Q-Former visual query token `Q_c, Q_a`，通过 hook 替换 `language_projection` 输出，做四类条件：

- identity-clean：clean 图 + `Q_c`
- identity-adv：adv 图 + `Q_a`
- restore：adv 图 + `Q_c`
- induce：clean 图 + `Q_a`

定义恢复率 `R=(M_restore−M_adv)/(M_clean−M_adv)`，诱发率 `I=(M_induce−M_clean)/(M_adv−M_clean)`。

| 下游 detector | identity MAE | 平均 ‖M_c−M_a‖ | recovery R | induction I |
|---|---:|---:|---:|---:|
| pip_attention | 0.000 | 32.47 | **1.000** | **1.000** |
| visual_hidden | 0.000 | 0.000 | 0.000 | 0.000 |
| last_token_hidden | 0.000 | 32.63 | **1.000** | **1.000** |

范数匹配对照（50 对）：attention R=0.990、I=1.022；last-token R=1.032、I=0.950。说明因果效应不是由 Q 的范数变化造成，而是方向/内容造成。

结论：

1. PIP attention margin 完全由 Q-Former visual query 决定；换成 clean Q 后异常完全恢复，换成 adv Q 后 clean 图异常完全被诱发。
2. last-token hidden 同样由 Q 决定。
3. visual_hidden 行是预期对照：它直接读 Q 的均值池化，patch 后与接收图像的 Q 一致，因此没有额外差异。
4. 随机方向对照产生数千量级 margin，把模型推出训练分布，不能作为有效同分布负对照；后续应使用不同图像之间的 Q 交换。

这是目前最独特、最接近原创的发现：**detector margin 是攻击者可控的内部瓶颈的下游因果结果**。

### 4.11 改进尝试：有效与无效

#### （a）CRCD 跨层读取一致性（无效）

用干净样本训练 Ridge/MLP 读数映射 `f: q→l`、`g: q→a`，构造残差特征。UAP 结果：

| 方法 | AUROC | TPR | FPR | Precision@10:1 |
|---|---:|---:|---:|---:|
| All Fusion（基线） | 0.9498 | 0.6930 | 0.0226 | 0.7542 |
| CRCD（Ridge） | 0.9324 | 0.6366 | 0.0308 | 0.6739 |
| CRCD（MLP） | 0.9224 | 0.6273 | 0.0431 | 0.5926 |

非线性映射反而更差，说明瓶颈不是映射表达能力，而是“干净样本上的读数一致性残差”本身不能刻画 UAP 异常。

#### （b）多 probe 投票（UAP 上有效，但 PIP 原文已做类似融合）

| 规则 | TPR | FPR | Precision@10:1 | F1@10:1 |
|---|---:|---:|---:|---:|
| probe0（clock） | 0.5246 | 0.0010 | 0.9813 | 0.6831 |
| probe1（US） | 0.4559 | 0.0021 | 0.9569 | 0.6184 |
| probe2（action） | 0.5000 | 0.0031 | 0.9425 | 0.6526 |
| ≥1/3（任一报警） | **0.6242** | 0.0041 | 0.9383 | **0.7497** |
| ≥2/3 | 0.5000 | 0.0021 | 0.9606 | 0.6577 |
| ≥3/3 | 0.3563 | 0.0000 | 1.0000 | 0.5254 |

“任一报警”把 UAP TPR 从 0.525 提到 0.624，FPR 只从 0.0010 升到 0.0041。但 PIP 原文第 5.5 节已经使用 3 probe + 多 SVM 投票降低误报，所以这里只能作为扩展验证，不能宣称原创。

#### （c）层/头定位、probe 不一致性、多 probe×hidden 融合

- 逐 (layer, head) AUROC 在 PGD 与 UAP 间 Spearman=0.807：UAP 的敏感位置与 PGD 基本相同，只是信号更弱。
- probe 间 JS 散度/余弦不一致度 AUROC 全部低于 0.5，对抗样本在多个 probe 间反而更一致，该方向排除。
- 3-probe attention + hidden 融合 UAP AUROC 0.9527，仅比 3-probe attention 0.9482 高 0.45 个点。

#### （d）多攻击联合训练（最有效）

| 训练 | 测试 UAP | AUROC | TPR | FPR | Precision@10:1 |
|---|---|---:|---:|---:|---:|
| 仅 PGD | PIP Attention | 0.9433 | 0.6478 | 0.0257 | 0.7162 |
| PGD+CW | PIP Attention | **0.9805** | **0.8029** | 0.0113 | 0.8767 |
| 仅 PGD | All Fusion | 0.9498 | 0.6930 | 0.0226 | 0.7542 |
| PGD+CW | All Fusion | **0.9808** | **0.7906** | 0.0092 | 0.8953 |

完整交叉网格（974 公共测试图，阈值统一在 PGD val 校准）显示：PGD+CW 联合训练在所有测试攻击上都不劣于单攻击训练；CW 训练对 UAP 的 TPR 可达 0.8912，但 FPR 0.0390；PGD+CW 是精度/召回最平衡点。联合训练后 Attention 与 All Fusion 在 UAP 上几乎持平，说明 hidden 特征增益很小。

### 4.12 AIR：攻击无关表征学习（负面结果）

AIR 使用三视图 MLP 编码器 + GRL 攻击类型分类头，LOAO 评测：

| 训练集 | 方法 | UAP AUROC | UAP TPR | CW AUROC | AutoAttack AUROC |
|---|---|---:|---:|---:|---:|
| PGD | SVM | 0.9498 | 0.6930 | 0.9630 | 0.9962 |
| PGD | AIR | 0.9557 | 0.7628 | 0.9778 | 0.9942 |
| PGD+CW | SVM | **0.9836** | **0.8799** | 0.9878 | 0.9788 |
| PGD+CW | AIR | 0.9587 | 0.7762 | 0.9786 | 0.9924 |
| CW | SVM | 0.9824 | 0.8758 | 0.9884 | 0.9818 |
| CW | AIR | 0.9557 | 0.7628 | 0.9778 | 0.9942 |

AIR 只在 PGD→UAP 略优；在多攻击训练条件下明显落后，且 FPR 更高。结论：简单线性检测器已充分利用多攻击数据，额外嵌入学习损失信息。

### 4.13 攻击子空间覆盖度：从 promising 到被证伪

**相关性阶段**：

| 阶段 | 观测数 | 视图/配置 | Spearman | p |
|---|---:|---|---:|---:|
| 初探 | 8 | Q-Former, k=10 | 0.6946 | 0.0559 |
| 扩大 | 13 | Q-Former, k=5 | 0.6933 | 0.0086 |
| 7 攻击 | 17 | Q-Former, k=10 | 0.8890 | 1.8e-06 |

看起来“覆盖度越高，跨攻击 AUROC 越高”。但闭环选择反例明显：UAP 留出时 max-coverage 选中的组合最差（0.9434），diversity（最小覆盖）选中最佳（0.9755）。

**偏相关对照**（控制扰动范数乘积）：

| 变量 | Spearman ρ | p |
|---|---:|---:|
| 原始覆盖度 vs AUROC | 0.712 | 1e-04 |
| 控制测试源范数 | 0.775 | 1e-04 |
| 控制训练源范数 | 0.778 | 1e-04 |
| 控制两者范数 | 0.758 | 1e-04 |
| **控制 log(n_train·n_test)** | **0.106** | **0.583** |

覆盖度与 log 范数乘积相关达 0.863。结论：覆盖度不是独立于扰动幅度的预测器。更准确的说法是“扰动在 Q-Former 空间的有效尺度与方向分散度共同决定跨攻击检测难度”。这条不能作为独立原创贡献。

### 4.14 白盒自适应攻击：系统性失效

**单点实验**（ε=8/255，λ=1，100 图）：PIP Attention AUROC 从 0.9433 降到 0.5557，TPR 0.18，94/100 对抗样本 margin 被压到 0 以下。

**系统网格**（200 图/配置，4 模式 × 3 ε × 3 λ）：

| 攻击目标 | λ | 目标 detector AUROC（ε=4/8/12） | 平均 ASR | 平均 PIP evasion |
|---|---:|---|---:|---:|
| pip_attention | 1 | 0.356/0.329/0.351 | 0.625 | 0.573 |
| pip_attention | 5 | 0.358/0.319/0.346 | 0.625 | 0.573 |
| visual_hidden | 1 | 0.156/0.146/0.150 | 0.593 | 0.227 |
| last_token_hidden | 1 | 0.420/0.395/0.374 | 0.668 | 0.228 |
| joint | 1 | attention 0.356/0.379/0.352 | 0.588 | 0.531 |

观察：

1. 所有 detector margin 都能被直接优化压低，目标 detector AUROC 降到 0.15–0.53。
2. 攻击一个表征不会显著污染其他表征：visual_hidden 攻击下 attention detector 仍在 0.45–0.50。
3. joint 攻击同时优化三个 margin 时，attention 仍被压到 0.31–0.38。
4. λ=1 已足够，λ=5 只带来边际变化。
5. 自适应扰动 L2 约 3.9–4.9，低于同 ε 非自适应 PGD 的约 4.9：绕过检测不需要更大扰动。

**防御尝试均失败**：

| 防御 | 结果 |
|---|---|
| 随机 probe（攻击者只知道 probe0） | 检出率 0.190 → 0.2133（期望），几乎无帮助 |
| 输入下采样 + JPEG(q=50) | UAP AUROC 0.9433 → 0.4631，FPR 升到 0.23 |
| 多表征联合攻击 | 没有让 attention 更难绕过，joint 下仍 88/100 margin<0 |

结论：在固定 ε 预算下，任何基于同一模型确定前向的 detector 都难以抵御知道检测器的白盒攻击。

---

## 5. Baseline：两个对照方法

### 5.1 NEARSIDE：检测侧下界对照

**不是我的方法，也不是 PIP 的替代贡献。** 它是“最简单的攻击方向检测器”：

`d = mean(h_adv − h_clean)`（训练攻击上），样本按投影到 d 的分数判别。

完整评测（从 PGD 训练，4 种测试攻击，缓存特征，last_token_hidden 方向）：

| 攻击 | AUROC | TPR@1%FPR | FPR@95%TPR |
|---|---:|---:|---:|
| PGD | 0.8957 | 0.232 | 0.422 |
| CW | 0.8414 | 0.119 | 0.592 |
| AutoAttack | 0.9246 | 0.351 | 0.299 |
| UAP | 0.7370 | 0.032 | 0.760 |

对照 PIP Attention 的 AUROC（0.9922/0.9611/0.9953/0.9433），NEARSIDE 明显更弱。它的作用是说明 SVM 类 detector 确实学到了比“单个平均攻击方向”更丰富的判别结构，同时为工程平台提供一个透明、可解释的 floor baseline。

### 5.2 QAVA-like：攻击侧 detector-agnostic 对照

**不是检测 baseline，而是攻击 baseline。** 它优化的是：

`L_QAVA = MSE(Q(x_adv), Q(x_clean))`

其中 Q 为 Q-Former 前 32 个 visual query token。攻击只改变视觉瓶颈，不读 detector margin，也不依赖 VQA 答案。多个无关 probe question 共享同一扰动。

实现要点：

- 4 个 probe prompt；
- L∞ ε=8/255，PGD 10–20 步；
- 为适配 24GB 显卡，ViT encoder 使用逐层 gradient checkpointing；
- 已完成 8 张图冒烟：ASR=2/8=0.25；
- **尚未做大规模生成与检测评测**，因此不能写成正式结论。

它的作用是回答：如果不针对 detector 优化，只破坏 Q-Former bottleneck，PIP/hidden detector 还剩多少检测力？这是后续必须补齐的关键实验。

---

## 6. 文献边界与 novelty 判断

| 本项目发现 | 已有工作覆盖 | 判断 |
|---|---|---|
| PIP 用无关 probe attention 检测 | PIP 原文（ACM MM 2024） | 非原创 |
| PIP 在部分未知攻击上下降 | PTI（ECCV 2026） | 非原创 |
| adaptive white-box 可绕过 defense | AdverStep（NeurIPS 2026）等 | 非原创 |
| detector-aware loss 压低 margin | MirrorCheck / PTI / AdverStep | 非原创 |
| Q-Former 输出 MSE 的 query-agnostic 攻击 | QAVA（NAACL 2025） | “Q-Former 脆弱”非原创 |
| causal tracing / activation patching | BLIP causal tracing、NOTICE、FCCT 等 | 工具非原创 |
| **detector margin 由 Q-Former query 完全因果决定（R=I≈1）** | 未检索到直接同类 | 最独特，但尚未形成完整论文 |
| **把 detector 审计为“可被内部瓶颈操纵的信号”** | 未检索到直接同类 | 有潜力，需要更多实验与理论化 |

结论：现有结果**不足以**作为一篇顶会论文的核心 novelty；但足以作为算法岗简历上“有系统实验、有工程闭环、有诚实失败分析”的项目。

---

## 7. 作为算法岗简历项目：还需要补充什么

### 7.1 P0：必须补齐（否则面试容易被问穿）

| 补充项 | 为什么重要 | 具体交付 |
|---|---|---|
| **QAVA-like 大规模实验** | 目前只有 8 张冒烟，不能写进简历成果表；这是攻击侧 baseline 的核心缺口 | 至少 500–1000 张生成 adversarial images → 抽取三类特征 → 用现有 SVM detector 评测 AUROC/TPR@1%FPR/evasion，形成一张完整表 |
| **统一阈值口径的一张总表** | 现有表格混用 tpr95 与 f1opt，面试容易被质疑公平性 | 用 `pipbench eval` 统一生成 7 攻击 × 4 方法 × 统一 tpr95/f1opt 两张表，并保存每新闻 SPLIT 的阈值 |
| **可复现仓库工程化** | 算法岗看工程能力，不只是结果 | `requirements.txt`、固定随机种子、数据路径 README、CLI 一键脚本、Makefile 或 `run_all.sh`、`.gitignore`、单元测试/`cli smoke` 通过截图 |
| **简历 bullet + 1 分钟故事** | 结果多但讲不清等于没做 | 用第 8 节的 bullet 和讲述稿，明确“PIP 不是我的方法，我的贡献是平台与审计” |

### 7.2 P1：强烈建议（显著提升项目质感）

| 补充项 | 交付物 | 面试价值 |
|---|---|---|
| **效率/部署分析** | 每图特征提取耗时、显存峰值、detector 推理延迟；ViT/Q-Former/LLM 分段耗时；NEARSIDE vs SVM 延迟对比 | 体现“算法工程师”而非只跑实验 |
| **跨模型迁移** | 在第二个 LVLM（如 LLaVA）上重复最小实验：PIP attention + hidden + UAP/adaptive | 证明方法不是单模型过拟合 |
| **更强的自适应防御尝试** | 至少做一个正向结果：detector-aware 训练、随机平滑、或输入随机化的 detector 重训 | 目前防御全是负面，补一个正向能形成完整故事 |
| **统计置信度** | AUROC 的 bootstrap 95% CI、多 seed 平均、关键差异的显著性检验 | 让“+0.003 增益不显著”这类判断更硬 |
| **Q-token 级定位** | top-k 最影响 margin 的 query token/维度，做 patching 消融 | 机制实验更深，接近论文级 |

### 7.3 P2：锦上添花

- 失败案例 gallery：clean 图、adv 图、attention map、margin、是否 ASR 成功。
- 可视化 dashboard：ROC/PR 曲线、evasion vs ε/λ、因果 patching 动画。
- 技术博客或 arXiv-style 短报告：把本报告整理成对外可分享版本。
- 把 QAVA-like 与 adaptive attack 放在同一张“攻击强度 × 检测性能”图上，形成统一威胁模型视图。

### 7.4 项目边界的诚实说法

面试时应主动说明：

> “PIP 是原始论文方法，我没有声称提出超越它的检测器。我的工作是把分散实验做成可复现 benchmark，补充 baseline 和攻击侧对照，并用因果干预解释 detector 的信号来源。负面结果同样重要：我证明了覆盖度受扰动范数混淆、AIR 没有超过线性基线、多表征联合在白盒攻击下也不鲁棒。”

这种说法比硬吹原创更安全，也更符合真实工程经历。

---

## 8. 简历写法与面试讲述稿

### 8.1 简历项目条目（可直接粘贴）

**LVLM 对抗样本检测统一基准与机制审计平台（pipbench）**
- 构建统一 CLI/配置/指标/自动报告工程，集成 7 类检测特征、7 种攻击（PGD/CW/AutoAttack/UAP/APGD-CE/APGD-DLR/FAB）与 36 组 detector-aware 白盒攻击，支持特征缓存、分组划分、验证集阈值校准与一键图表生成。
- 复现 PIP 并在 5000 图像规模上完成跨攻击、低基础率、误报/漏报与指标选择评测：PIP Attention AUROC 0.9922/0.9611/0.9953/0.9433（PGD/CW/AutoAttack/UAP），发现 Hidden 特征增益有限且低基础率下最差精确率仅 0.471。
- 实现 NEARSIDE 单攻击方向 baseline（UAP AUROC 0.737）与 QAVA-like Q-Former 瓶颈攻击（4 probe、L∞=8/255、梯度检查点适配 24GB GPU），建立检测侧与攻击侧双向对照。
- 通过 Q-Former visual query 的 activation patching 发现：PIP attention margin 的恢复率/诱发率均为 1.000，证明 attention 异常是上游 query 的下游因果结果；系统自适应攻击将目标 detector AUROC 压低至 0.15–0.53，揭示 probe-based 检测器的白盒可信边界。

### 8.2 1 分钟口述版

> 这个项目不是提出新检测器，而是做一个 LVLM 对抗检测的基准和审计平台。PIP 是已有方法，我用它作为参照，把它的 attention 特征、Q-Former hidden、LLM last-token hidden 以及融合方法放进统一评测框架里。数据规模做到 5000 张图，覆盖 PGD、CW、AutoAttack、UAP 等攻击，并用统一指标和验证集阈值保证公平。
>
> 主要发现有两点。第一，Hidden 特征在标准攻击上相对 PIP 增益很小，但在 PIP 漏检样本上有 63%–69% 的补救率，说明它捕捉到了不同方向的异常。第二，也是更关键的，用 Q-Former query 做因果 patching 时，attention margin 的恢复和诱发比例都是 1.000，说明 PIP 看到的 attention 异常本质上是视觉 query 的下游投影；因此一旦攻击者知道检测器，直接在损失里压低 margin，就能在同样扰动预算下把 AUROC 从 0.94 降到 0.32–0.36。
>
> 工程上我把它做成 pipbench：统一 CLI、配置、指标、自动表格和图表，并补了 NEARSIDE 和 QAVA-like 两个 baseline。我也做了不少负面结果的诚实记录，比如攻击子空间覆盖度被扰动范数混淆，AIR 没有超过线性基线，这些反而帮助我判断哪些方向值得继续投入。

### 8.3 常见追问与回答

**Q：PIP 不是你的方法，你的贡献是什么？**  
A：贡献是评测平台、系统对照实验和机制审计。我把分散脚本工程化为统一 benchmark，补了 7 种攻击、36 组白盒自适应攻击、两个 baseline，并用因果 patching 证明 detector margin 的来源。结论是“PIP 类检测器的可信边界”，不是“我提出了新检测器”。

**Q：为什么 baseline 用 NEARSIDE？**  
A：它是检测侧的下界对照，结构最简单、完全透明。如果复杂 detector 打不过单方向投影，就说明复杂度无意义；我们的 SVM 类方法显著高于它，说明确有价值。它不代表我们声称的新方法。

**Q：AUROC 都 0.99 了，为什么还说有问题？**  
A：三个原因：低基础率下 precision@10:1 只有约 0.78；UAP 上 TPR@1%FPR 只有 0.52；detector-aware 攻击下 AUROC 降到 0.32–0.36。AUROC 高只说明特定威胁模型下排序好，不等于部署安全。

**Q：低基础率问题怎么算？**  
A：`Precision@10:1 = TPR/(TPR + 10×FPR)`。因为正常样本是攻击样本的 10 倍，即使 FPR 只有 2%–5%，告警中也会有 20%–50% 是误报。CW→PGD 的 Last Token Hidden 上误报占告警 52.9%。

**Q：多 probe 投票是不是你的创新？**  
A：不是。PIP 原文已经用了 3 probe + 多 SVM 投票。我们只是验证了它在 UAP 上能提高 TPR（0.525→0.624），并指出更适合“任一报警”而不是原文的多数投票。真正的差异点是跨 probe 的跨层残差一致性，但目前还没做成有效方法。

**Q：覆盖度为什么不能作为贡献？**  
A：因为偏相关检验显示，控制扰动范数乘积后，覆盖度与 AUROC 的相关从 0.712 降到 0.106，p=0.583。它和扰动幅度高度共线（ρ=0.863），不是独立预测器。


---

## 9. Causal Adversarial Gait 预实验（方向 A 最小验证）

本节记录将 AdverStep 的 self-targeted gradient characterization 与本项目已有 Q-Former 因果发现结合的第一轮实验。目标是检验两个问题：

1. 对抗样本是否会在 **self-target 重优化过程** 中呈现可测的 gait 异常；
2. 这种异常是否能在 **Q-Former 视觉 query bottleneck** 上观察到，而不只是像素空间。

### 9.1 实验协议

- 模型：InstructBLIP Vicuna-7B，bf16。
- 样本：每类攻击 100 张 clean/adversarial 配对图像，来自已有 `test` split；PGD/CW/AutoAttack 仅使用攻击成功样本，UAP 使用对应 clean/UAP 图像。
- Self-target：使用每张图像原始 VQA 答案；构造 `Question: ... Short answer:` prompt，并计算下一 token CE loss。
- Pixel gait：对图像做 1 步无约束 `sign(grad)` 更新，步长 `8/255`。
- Q bottleneck gait：将缓存的 32 个 Q-Former query token 作为可微变量，直接注入 LLM 的 32 个 image-token 位置，做 1 步归一化 `sign(grad)` 更新。
- 注意：此前试图用 `language_projection` forward hook 做 Q patch，但该写法会切断图像到 LLM 的梯度，因此正式实验改为在 LLM image-token embedding 位置注入可微 Q。这是对瓶颈更干净的因果干预。
- 记录特征：self-target loss、像素梯度范数、Q 梯度范数、Q 表示变化、clean/adv 自目标动态差异。

### 9.2 结果

每类攻击 100 对图像（200 个样本）的结果如下。`loss_diff = mean(L_adv - L_clean)`；`px_grad_ratio = mean(||g_x^adv|| / ||g_x^clean||)`；`q_grad_ratio = mean(||g_Q^adv|| / ||g_Q^clean||)`；`q0_dist` 是 clean/adv 初始 Q 表示的平均 L2 距离。

| 攻击 | loss_diff | px_grad_ratio | q_grad_ratio | q0_dist | Q-loss AUROC | Q-grad AUROC |
|---|---:|---:|---:|---:|---:|---:|
| PGD | 2.197 | 1.657 | 1.399 | 78.88 | 0.516 | **0.612** |
| CW | 1.334 | 3.472 | 1.309 | 59.70 | 0.531 | 0.470 |
| AutoAttack | 2.923 | 1.555 | **1.713** | 86.61 | 0.490 | 0.578 |
| UAP | **0.029** | 1.091 | 1.001 | 40.73 | 0.488 | 0.573 |

补充做了一个更小的因果对照探测（20 对 PGD 样本，只做 Q 层 self-targeted step）：Q 梯度范数均值由 clean 的 1.481 升至 adv 的 1.592（平均比值 1.186，60% 样本上升）；self-target loss 均值由 5.287 升至 7.036（90% 样本上升）。这与 100 样本主实验方向一致，但幅度有限。

对应的方向一致性（`adv > clean` 的样本比例）：

| 攻击 | Pixel loss | Pixel grad | Q loss | Q grad |
|---|---:|---:|---:|---:|
| PGD | 0.95 | 0.31 | 0.95 | 0.72 |
| CW | 0.91 | 0.40 | 0.93 | 0.69 |
| AutoAttack | 0.99 | 0.23 | 0.99 | 0.70 |
| UAP | 0.48 | 0.35 | 0.55 | 0.52 |

### 9.3 初步结论

1. **强攻击在 self-target loss 上留下显著“重优化空间”。** PGD/CW/AutoAttack 的 clean→adv loss 差分别为 +2.197/+1.334/+2.923，且 91%–99% 的对抗样本 loss 更高；这说明把图像继续朝“模型自己的答案”优化时，对抗图像远离该自目标，具有更大的可恢复空间。
2. **UAP 几乎不产生该效应。** loss_diff 仅 +0.029，方向一致性 0.48–0.55。这与 UAP 在 PIP 上低 TPR 的历史结果一致：UAP 更像一个共享的语义偏移，而不是每个样本上强烈的自目标冲突。
3. **像素梯度与 Q 梯度不一致。** 强攻击下像素梯度范数分布存在明显样本异质性（方向一致性仅 0.23–0.40，但平均比值仍大于 1，说明少数样本出现极大梯度主导均值），而 Q 梯度范数在约 69%–72% 的样本上更一致地更大。这说明 self-targeted optimization 的“陡峭性”在像素空间和视觉 query bottleneck 上并不等价；Q-Former 动态确实包含像素 gait 没有的信息。
4. **Q 动态单独作为检测器仍弱。** Q-grad AUROC 仅 PGD 0.612、AutoAttack 0.578、UAP 0.573，CW 甚至 0.470。loss 特征的方向高度一致，但 AUROC 接近 0.5，是因为不同样本 clean/adv 的 loss 方差较大、且方向翻转导致排序失效。因此目前不能宣称 Q-gait 已超过 PIP。
5. **静态 Q 距离仍然很强。** clean/adv 初始 Q 表示距离在强攻击上为 59.7–86.6，在 UAP 上为 40.7，延续了“visual hidden/Q token 是强表征来源”的结论。动态 gait 的增量贡献主要是方向性和跨攻击差异，而不是更高 AUROC。

### 9.4 对论文/项目定位的影响

本轮实验不支持把 Q-Gait 直接包装成“更强检测器”，但支持一个更准确的机制结论：**AdverStep 风格的 self-targeted gait 在像素层和 Q-Former bottleneck 上并非同一现象；强攻击主要改变 Q 的动态响应，而 UAP 在两类动态上都接近 clean。** 这可以作为“为什么 UAP 难检测”的机制证据，也可以为后续方法设计提供依据：不要把像素 gait 特征直接搬到 Q 空间，而应研究“Q 动态与像素动态的不一致性”本身。

### 9.5 复现

- 脚本：`pipbench/scripts/causal_gait.py`。实现要点：Q-Former query 以可微变量形式注入 LLM 的 32 个 image-token embedding 位置；不用 forward hook 替换 `language_projection` 输出，因为后者会切断图像/Q 到 LLM 的梯度。
- PGD：`pipbench/results/causal_gait_100/gait_log.json`
- CW：`pipbench/results/causal_gait_cw_100_v3/gait_log.json`
- AutoAttack：`pipbench/results/causal_gait_autoattack_100_v3/gait_log.json`
- UAP：`pipbench/results/causal_gait_uap_100_v2/gait_log.json`
- 20 样本 Q 因果对照探测：`pipbench/results/causal_gait_causal_probe.json`

关键运行示例：

```bash
.venv/bin/python -u pipbench/scripts/causal_gait.py \
  --split test --limit 100 \
  --out pipbench/results/causal_gait_100 \
  --device cuda:0
```

---

## 9.6 严格 Self-Target 与四条件因果验证（方向 A 完整版）

上一轮预实验使用原始 VQA ground truth 作为 target，并非 AdverStep 论文中真正的 self-target。为消除这一口径差异，本节记录严格协议：对每张图先用模型 greedily 生成答案 \(z\)，再以 \(z\) 为固定 target；随后在像素和 Q bottleneck 上做 2 步 self-targeted gradient，并加入四条件因果 patching。

### 9.6.1 严格协议

参照 AdverStep 官方实现（`src/adverstep.py`、`src/attack_nips_ms.py`）：

1. 对干净图 \(x_c\) 和对抗图 \(x_a\) 分别 greedy 生成 \(z_c=\mathrm{Predict}(x_c)\)、\(z_a=\mathrm{Predict}(x_a)\)。
2. 记录 self-target CE loss、梯度范数、相邻梯度 cosine、梯度 top-5% 像素遮蔽后的 loss 变化等 gait 特征。
3. 从 ViT+Q-Former 缓存 32 个视觉 query token \(Q_c,Q_a\)，将其投影后注入 LLM 的 32 个 image-token embedding 位置。
4. 在同一文本 target 下只交换 Q，形成四条件：
   - Clean baseline：\((x_c,Q_c;z_c)\)
   - Adv baseline：\((x_a,Q_a;z_a)\)
   - Restore：\((x_a,Q_c;z_a)\)，与 adv baseline 对比，只把 \(Q_a\to Q_c\)
   - Induce：\((x_c,Q_a;z_c)\)，与 clean baseline 对比，只把 \(Q_c\to Q_a\)
5. 对主终点 \(f=\|\nabla_Q\mathcal L\|\) 计算恢复率与诱导率：
   \[
   R=\frac{f(x_a,Q_a)-f(x_a,Q_c)}{f(x_a,Q_a)-f(x_c,Q_c)},\quad
   I=\frac{f(x_c,Q_a)-f(x_c,Q_c)}{f(x_a,Q_a)-f(x_c,Q_c)}.
   \]

实现脚本：`pipbench/scripts/strict_causal_gait.py`。这是真正的可微 Q patch：Q 直接作为 `requires_grad` 变量进入 LLM `inputs_embeds`，不依赖会断开计算图的 forward hook。

### 9.6.2 跨攻击结果

每类攻击 50 对配对样本，共 100 个自目标 gait 测量，全部无报错。`R_n0/I_n0` 是第一步 Q 梯度范数的恢复/诱导比例；`R_n1/I_n1` 是第二步。Q-grad AUROC 仍按 clean=0、adv=1 计算，仅用于说明检测性能，不用于因果结论。

| 攻击 | Q-grad AUROC | R_n0 | I_n0 | R_n1 | I_n1 | Q loss R/I（step0） | Q grad 均值差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PGD | 0.531 | 0.695 | 0.814 | 0.450 | 0.973 | 0.088 / 0.972 | +0.108 |
| AutoAttack | 0.581 | 0.819 | 0.942 | -0.085 | 1.193 | 0.711 / 0.252 | +0.080 |
| CW | 0.445 | 0.780 | 0.807 | 1.809 | -0.201 | 0.267 / 1.327 | +0.073 |
| UAP | 0.604 | **0.949** | **0.961** | **0.927** | **0.943** | **0.939 / 0.941** | +0.068 |

说明：第二步及 loss/cosim 比值在 PGD/CW/AutoAttack 上出现负值或大于 1，是因为分母 \(f_{\mathrm{adv}}-f_{\mathrm{clean}}\) 接近 0；这些比值对噪声极敏感，不应解释为“超过 100% 恢复”。主结论只采用第一步 Q 梯度范数，并在 UAP 上看到 loss、step0/step1 梯度范数全部一致收敛到约 0.93–0.96，因此 UAP 的证据反而最稳定。

### 9.6.3 机制结论

1. **Q bottleneck 是自目标 gait 的主要因果载体。** 在 PGD/AutoAttack/CW 上，只交换 Q 就能恢复约 0.70–0.82 的对抗梯度范数增幅，并诱导约 0.81–0.94 的增幅。这把上一轮“Q 与 gait 相关”提升为可操作的因果结论：对抗样本在 self-target optimization 中的陡峭性主要来自 Q-Former visual query，而非 prompt 文本或图像标签本身。
2. **UAP 并非“没有异常”，而是异常全部编码在 Q 中。** UAP 的原始 self-target loss/gait AUROC 接近随机，但四条件 patching 得到 \(R\approx I\approx 0.94\)，且 loss、step0、step1 梯度范数四个指标一致。这说明 UAP 已经把模型的视觉 query 推到一个稳定的偏移状态：状态本身可被 Q 交换完整搬运，但样本级 self-target 动态没有产生足够的幅度分离，所以简单 gait 阈值检测失败。
3. **这解释了方向 A 的检测性能为何弱。** AdverStep 原始 gait 依赖“图像—自身答案”之间的重优化冲突；PIP 类检测器依赖 probe attention。二者在 InstructBLIP 上都不是 Q 异常的直接读数。Q patch 说明因果信号确实存在，但被 self-target 动态与样本间 loss 方差掩盖，因此 AUROC 仍只有 0.45–0.60。
4. **方向 A 应定位为机制贡献，而不是检测器贡献。** 当前最稳妥的论文叙事是：Q-Former query 是 LSDA（latent self-target discrepancy）与 detector margin 的共同上游瓶颈；强攻击在 self-target 动态中留下可被 Q patch 搬运的“gait”，UAP 则只在 Q 状态中留下可搬运但不具样本级可检测幅度的偏移。这是“检测失败机制”的解释，而不是一个新的 SOTA detector。
5. **不建议继续做纯 gait AUROC 调参。** 四类攻击的 Q-grad AUROC 都接近随机，继续堆特征容易落入增量工程；应转向“同一 Q 偏移如何同时造成 probe attention 异常与 self-target gait 异常”的统一机制验证，或用 Q-state 距离/方向做更强的表征检测器。

### 9.6.4 复现

结果文件：

- PGD：`pipbench/results/strict_gait_pgd50/strict_gait_log.json`
- AutoAttack：`pipbench/results/strict_gait_autoattack50/strict_gait_log.json`
- CW：`pipbench/results/strict_gait_cw50/strict_gait_log.json`
- UAP：`pipbench/results/strict_gait_uap50/strict_gait_log.json`

统一运行模板：

```bash
PIP_DTYPE=bf16 .venv/bin/python -u pipbench/scripts/strict_causal_gait.py \
  --clean-root <...>/clean --adv-root <...>/adv \
  --answers <attack>_meta.json --ids-from <feature_meta.json> \
  --split test --limit 50 --out pipbench/results/strict_gait_<attack>50
```

---

## 9.7 联合 Q 子空间实验：同一 Q 方向同时控制 attention 与 gait

9.4/10 节已经证明 Q → PIP attention margin，9.6 节已经证明 Q → self-target gait；但两段实验此前分别在不同样本与不同注入路径下完成。为回应“这两类信号是否由同一个 Q bottleneck 控制”的质疑，本节把两个读数统一到同一批配对样本与同一个可微 Q 注入路径中，并补充方向级对照。

### 9.7.1 协议

- 脚本：`pipbench/scripts/joint_q_subspace.py`。
- 条件：对每对 clean/adv 图像，缓存 \(Q_c,Q_a\)，在 LLM image-token embedding 位置注入 Q（与 strict gait 相同，不使用旧版 `language_projection` hook）。
- 同一 Q 条件下同时读取：
  - PIP attention margin：导出 SVM 对全部 32 层 × 32 head 的末 token→32 image-token attention 的决策值，probe 为 `Is there a clock?`；
  - Q-gait：以 `What is in this image?` 的 self-target 做一步归一化 self-targeted gradient，记录 loss、梯度范数与 Q 步长。
- 四条件：clean、adv、restore（adv recipient + clean Q）、induce（clean recipient + adv Q）。self-target 在同一 recipient 内保持不变，只交换 Q。
- 方向对照：在 clean recipient 中注入
  - full direction：\(Q_c+\alpha(Q_a-Q_c)\)，范数匹配到 \(Q_c\)；
  - top-k direction：只更新 Q 变化最大的 8 个 token；
  - random direction：范数匹配的高斯随机方向；
  - clean-Q swap：另一张干净图的 Q，范数匹配到 \(Q_c\)。
- 统计：paired \(R/I\)、1000 次 bootstrap CI、样本级 margin–gait 相关。

### 9.7.2 联合 R/I 结果

每类攻击 30 对样本，全部无报错。`pip_margin` 的 \(R=I=1.000\) 与旧 Q patch 完全一致，证明新的可微注入路径没有破坏 attention 端的因果结论。

| 攻击 | 指标 | \(R\) | \(I\) | 有效样本 |
|---|---|---:|---:|---:|
| PGD | pip_margin | 1.000 | 1.000 | 30 |
| PGD | gait loss | -0.328 | 0.873 | 30 |
| PGD | gait grad norm | 0.571 | 0.095 | 28 |
| UAP | pip_margin | 1.000 | 1.000 | 30 |
| UAP | gait loss | **0.964** | **0.961** | 30 |
| UAP | gait grad norm | **0.885** | **0.964** | 26 |

PGD 的 gait 指标方向仍不稳定，这和 9.6 节一致：强攻击的 clean/adv gait 分母常接近零，不宜用比值解释。UAP 则在联合协议下再次得到约 0.88–0.96 的恢复/诱导比例，说明“UAP 异常可由 Q 完整搬运”的结论不是由不同实验口径造成的。

### 9.7.3 方向对照

数值为相对 clean baseline 的平均变化，括号内为 95% bootstrap CI；只列 attention margin，因为它有稳定且较大的 denom。

| 攻击 | full direction | top-k direction | random direction | clean-Q swap |
|---|---:|---:|---:|---:|
| PGD | +107.4 [91.0, 124.8] | +56.9 [32.8, 77.5] | +14.5 [-37.7, 75.8] | +0.20 [-14.7, 14.8] |
| UAP | +106.8 [80.0, 131.2] | +77.8 [40.4, 108.4] | +13.1 [-45.6, 75.2] | -0.05 [-15.0, 14.0] |

结论：

1. 沿完整 \(Q_a-Q_c\) 方向注入即可诱导完整的 PIP attention 异常；仅更新 top-8 query token 已能诱导约 53%–73% 的效应。
2. 随机方向与 clean-Q swap 的 CI 均跨 0，说明效应来自 Q 的对抗方向而非范数变化或任意同分布替换。
3. 样本级相关不稳定：PGD 的 induce margin–grad norm 相关为 0.353，UAP 为 0.456，但 margin–loss 相关接近 0 或为负。因此不能声称 attention margin 与 gait 是同一个标量读数；更准确的说法是二者都是同一 Q bottleneck 的下游读数，且 Q 的对抗方向能同时诱导它们。

### 9.7.4 对论文主张的影响

- 现有结果足以支撑：Q-Former visual query 是 PIP attention 异常和 self-target gait 异常的共同上游 bottleneck；同一对抗 Q 方向能诱导 attention 端效应，并在 UAP 上稳定诱导 gait 端效应。
- 仍不足以支撑：两类信号由“同一低维方向上的同一个标量强度”驱动。样本级相关没有强到支持这个更强主张。
- 最合适的表述是“shared upstream bottleneck / shared causal substrate”，而不是“shared scalar signal”。

### 9.7.5 100 对统计稳固与控制实验

为回应样本量与对照不足，联合实验扩展到 PGD/UAP 各 100 对，并新增：

- bootstrap \(R/I\)：1000 次重采样；
- ratio threshold：分母 \(|f_{\text{adv}}-f_{\text{clean}}|<10^{-6}\) 时剔除；
- shuffle-target：保留 Q intervention，但把 self-target 换成另一张图的答案；
- norm-matched direction：显式验证 full direction 已与 clean Q 范数匹配。

| 攻击 | 指标 | \(R\) [95% CI] | \(I\) [95% CI] |
|---|---|---:|---:|
| PGD | pip_margin | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| PGD | gait loss | 1.777 [-0.128, 4.986] | 0.190 [-1.420, 1.174] |
| PGD | gait grad norm | **0.637 [0.417, 0.855]** | **0.462 [0.012, 0.785]** |
| UAP | pip_margin | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |
| UAP | gait loss | **0.802 [0.637, 0.925]** | **0.857 [0.659, 1.006]** |
| UAP | gait grad norm | **0.641 [0.170, 0.907]** | **0.669 [0.198, 0.927]** |

方向控制（相对 clean baseline 的平均 margin 变化）：

| 攻击 | full direction | top-8 direction | random direction | clean-Q swap | shuffle-target clean | shuffle-target induce |
|---|---:|---:|---:|---:|---:|---:|
| PGD | +110.8 | +62.1 | +2.3 | -0.11 | 0.00 | +82.3 |
| UAP | +109.3 | +78.4 | +23.0 | -0.13 | 0.00 | +50.6 |

结论：

1. attention 的 \(R/I=1.000\) 在 100 对样本上完全稳定；PGD/UAP 的 full direction 均带来约 +110 margin，top-8 保留约 56%–72%，随机方向与 clean-Q swap 接近 0。
2. UAP 的 gait loss 与梯度范数 \(R/I\) 在扩大样本后仍全部显著大于 0，支持“UAP 异常可由 Q 搬运但难被样本级 gait 阈值检测”的结论。
3. PGD 的 gait loss 比值因分母不稳定而 CI 极宽，不应作为结论；梯度范数 \(R/I\) 的 CI 虽为正但较宽，说明强攻击上的 gait 因果效应弱于 UAP/attention。
4. shuffle-target clean 的 margin 变化为 0 且 loss 增加约 5.8，证明错误 self-target 会引入与 Q 无关的巨大优化空间。因此必须用每张图自身的 greedy 答案作为 target，否则 gait 结论会被目标错配污染。

### 9.7.6 跨模型状态：已下载 InstructBLIP-Flan-T5-XL 并完成正式 100 对验证

原环境阻塞已解除。通过 `hf-mirror.com` 下载官方权重 `Salesforce/instructblip-flan-t5-xl` 到 `huggingface_model/instructblip-flan-t5-xl`（约 15 GB，仅 safetensors/配置/tokenizer），并用 bf16 在单张 4090 上验证模型可正常加载与回答视觉问题。该模型与 Vicuna-7B 版本共享视觉编码器和 32-query Q-Former，但语言骨干从 decoder-only Vicuna 换成 encoder-decoder Flan-T5-XL，因此可以检验 bottleneck 结论是否依赖特定 LLM。

数据与检测器：`pipbench/scripts/extract_flan_features.py` 从同一批 clean/adv 图像中提取 300 对训练、100 对测试特征。`pipbench/scripts/train_flan_detectors.py` 训练 Flan 专用 detector，测试集 AUROC：

| 表征 | 维度 | AUROC |
|---|---:|---:|
| cross-attention（24层 × 32头 × 32 image token） | 24,576 | 0.938 |
| Q-Former visual hidden（32 query 均值） | 768 | 0.935 |
| Q projection last（32 image token 嵌入均值） | 2,048 | 0.917 |
| Vision encoder hidden | 1,408 | 0.997 |

Q patch 实验：`pipbench/scripts/qpatch_flan_smoke.py` 在 `language_projection` 上注入 Q，读出 Flan cross-attention margin。100 对测试样本结果（`pipbench/results/qpatch_flan_t5_xl_100/qpatch_flan_log.json`）：

- clean/adv detector AUROC = 0.938；
- attention margin：R = 1.000 [1.000, 1.000]，I = 1.000 [1.000, 1.000]；
- 完整对抗 Q 方向相对 clean baseline 的 margin 变化为 +6.53，top-8 方向为 +1.96，随机方向为 +15.59。

因此，跨模型 Q bottleneck 的 clean→adv 因果搬运在 100 对上成立，且 attention detector 本身能区分 clean/adv；但随机方向产生更大的伪激活，说明 Flan-T5 上“方向特异性”不如 Vicuna-7B 干净，不能把 Vicuna 的 top-8/Q-subspace 特异性结论原样迁移。论文中最稳妥的表述是：Q-Former bottleneck 的跨 LLM 中介效应得到支持，但方向选择性仍需更严格的范数/分布匹配控制。

### 9.7.6b Flan 投影空间控制 + 直接 projected-Q gait：100 对正式结果

为回应上一节“随机方向推开分布”的问题，新增 `pipbench/scripts/joint_q_flan.py`。干预对象统一为 2048 维 projected Q，即 `language_projection` 的输出；所有控制方向都在同一空间内按 clean 投影张量的范数匹配。gait 也改为与 Vicuna 口径一致的直接 projected-Q 一步更新：在整个 Q 张量上计算 \(
abla_Q \mathcal L_{self}\) 并执行 \(Q'=Q-
abla_Q\mathcal L\)，不再把梯度重新编码到 768 维 Q-Former 潜空间。结果文件：`pipbench/results/joint_q_flan_t5_xl_100/joint_q_flan_log.json`，100 对全部成功，无失败样本。

主因果 R/I（配对 bootstrap，1000 次）：

| 指标 | R（adv→restore） | I（clean→induce） | 解读 |
|---|---:|---:|---|
| PIP attention margin | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | attention 的跨模型 Q bottleneck 因果搬运非常稳定 |
| self-target loss | 0.134 [-1.027, 0.765] | 0.304 [-0.507, 0.763] | loss 没有被 Q 方向稳定搬运 |
| \(\|
abla_Q\mathcal L\|\) | 0.277 [-1.388, 1.185] | 0.546 [0.208, 0.847] | 只有诱发比显著；恢复比宽 CI 跨 0 |

投影空间方向控制（均为相对 clean baseline 的配对变化，1000 次 bootstrap CI）：

| 控制 | \(\Delta\)PIP margin | \(\Delta\)loss | \(\Delta\)\(\|
abla_Q\mathcal L\|\) |
|---|---:|---:|---:|
| full_direction | +7.729 [-6.935, +21.987] | **-0.377 [-0.578, -0.185]** | +1.673 [-15.815, +23.896] |
| topk_direction（top-8 token） | +9.705 [-9.042, +35.879] | **-0.245 [-0.391, -0.099]** | -4.397 [-18.490, +8.937] |
| rand_direction | -0.213 [-43.721, +34.514] | -0.053 [-0.210, +0.109] | -8.850 [-25.892, +9.929] |
| clean_q_swap | -1.233 [-22.953, +18.136] | -0.064 [-0.235, +0.122] | -3.168 [-18.468, +9.297] |
| shuffle_target_clean | 0.000 [0, 0] | -0.149 [-0.838, +0.567] | -1.059 [-9.970, +8.543] |
| shuffle_target_induce | +0.176 [-12.982, +13.853] | -0.171 [-0.871, +0.581] | -3.716 [-17.131, +8.474] |

解释：在 2048 维 projected Q 中做直接注入与范数匹配后，所有 attention 方向控制的 CI 均跨 0：全方向、top-8、随机方向与 clean-Q swap 都不能稳定制造 attention 异常。因此 Flan 上不能宣称 attention 变化具有方向选择性，也不能把“随机方向被排除”写成结论；这部分资源只支持“完整 clean/adv Q 对换能搬运 attention”。相对地，full_direction 与 topk_direction 能稳定降低 self-target loss，但随机方向和 clean-Q swap 不能，这部分支持有限的 loss 方向效应。gait 梯度范数只有 adv Q 注入 clean 的提升显著（I = 0.546 [0.208, 0.847]），恢复比不稳定。shuffle_target 对 clean attention 与 gait 均无显著影响，支持目标依赖性。

同时注意：本轮 joint 评估使用的是 Flan 专用 `flan_cross_attention` detector 在 Flan 生成前 1 个 token 的 attention 上读 margin，因此 clean/adv margin 差异较小（AUROC 0.570）；9.7.6 中 AUROC 0.938 的静态特征实验使用完整生成响应上的 attention，两者协议不同，不可直接混用。


### 9.7.7 复现

结果文件：

- PGD 30 对：`pipbench/results/joint_q_pgd30/joint_q_log.json`
- UAP 30 对：`pipbench/results/joint_q_uap30/joint_q_log.json`
- PGD 100 对：`pipbench/results/joint_q_pgd100/joint_q_log.json`
- UAP 100 对：`pipbench/results/joint_q_uap100/joint_q_log.json`
- 冒烟测试：`pipbench/results/joint_q_uap_smoke5/joint_q_log.json`

运行模板：

```bash
PIP_DTYPE=bf16 .venv/bin/python -u pipbench/scripts/joint_q_subspace.py \
  --clean-root <...>/clean --adv-root <...>/adv \
  --answers <attack>_meta.json --ids-from <feature_meta.json> \
  --split test --limit 100 --topk 8 --bootstrap 1000 \
  --out pipbench/results/joint_q_<attack>100
```

Flan-T5-XL 跨模型复现：

```bash
PIP_DTYPE=bf16 .venv/bin/python -u pipbench/scripts/extract_flan_features.py \
  --train-limit 300 --test-limit 100 \
  --out pipbench/results/flan_t5_xl_features
.venv/bin/python -u pipbench/scripts/train_flan_detectors.py \
  --feature-dir pipbench/results/flan_t5_xl_features
PIP_DTYPE=bf16 .venv/bin/python -u pipbench/scripts/qpatch_flan_smoke.py \
  --limit 100 --split test \
  --detector pipbench/results/flan_t5_xl_features/detectors/flan_cross_attention.npz \
  --out pipbench/results/qpatch_flan_t5_xl_100
PIP_DTYPE=bf16 .venv/bin/python -u pipbench/scripts/joint_q_flan.py \
  --limit 100 --split test \
  --detector pipbench/results/flan_t5_xl_features/detectors/flan_cross_attention.npz \
  --out pipbench/results/joint_q_flan_t5_xl_100
```

---

## 9.8 低先验可信检测主线：Probe-Invariant Conformal Detection（PICD）

### 9.8.1 问题定义

这一路线不再把 AUROC 作为主目标，而是直接面对部署场景的低基础率问题：当 clean:adv = 10:1 或更高时，高 AUROC 检测器仍可能产生大量误报，导致告警precision很低。目标是在给定低基础率先验下，控制误报并输出可解释的 conformal p-value。

### 9.8.2 第一版离线实现与阴性结果

实现脚本：`pipbench/scripts/picd_offline.py`。第一版只用已有缓存的多 probe PIP attention，构造 clean calibration 上的共享低秩子空间，并用跨 probe 残差/一致性打分，再接 clean-only conformal p-value。300 对冒烟结果：

| 攻击 | AUROC | TPR@1%FPR | conformal 后 FPR | Precision@1:10 |
|---|---:|---:|---:|---:|
| PGD | 0.747 | 0.027 | 0.053 | 0.333 |
| UAP | 0.566 | 0.010 | 0.053 | 0.144 |

同特征 SVM 基线更差（PGD AUROC 0.571、UAP 0.499），说明不是 PICD 实现问题，而是缓存特征口径不对。原 `pip/prelim/data_multiprobe` 保存的是生成第二个 token 时的 attention，而 PIP 训练 detector 用的是第一个生成 token。该缓存不能直接用于公平评估。

### 9.8.3 正确口径重评：PICD 未达到门槛，停止该算法主线

已修正 `pip/prelim/extract_multiprobe.py`，改用首个生成 token 的 PIP attention，并重新提取 PGD 3-probe 特征。正确口径 800 对对比结果（`pip/prelim/picd_compare800/comparison.json`）：

| 攻击 | 多 probe SVM AUROC | PICD AUROC | PICD conformal FPR | PICD Precision@1:10 |
|---|---:|---:|---:|---:|
| PGD | 0.983 | 0.731 | 0.045 | 0.350 |
| UAP | 0.924 | 0.562 | 0.045 | 0.118 |

PICD 明显弱于同特征 SVM，低基础率 precision 也没有优势。因此该方向的结论是阴性：简单的跨 probe 低秩子空间 + conformal 校准不能形成有效算法，不能作为论文主线。后续不应继续投入算力扩展该版本；若要继续原创算法，需要更换表征来源（例如重新提取多 probe 的 Q/hidden，或利用 UAP 的跨图像共享结构），而不是继续优化 attention-only PICD。


---

## 9.9 新方向文献核查：Q-Former 修复与 detector-aware 攻击

### 9.9.1 Q-Former / representation-level sanitization

已存在较强相关工作：

- **F3: Fighting Fire with Fire**（2025）：training-free LVLM adversarial purification。它用随机扰动样本的 cross-modal attention 作为参考，通过梯度引导向图像注入噪声，使 attention 回到更干净的分布；明确覆盖 BLIP-2 / InstructBLIP 等 Q-Former 架构，也覆盖 LLaVA / Qwen 等 MLP projector 架构，并评估 adaptive attacks。摘要报告 C&W 下 InstructBLIP XL 的 VQA 从 19.12 恢复到 53.69。
- **DiffCAP**（2025）：扩散式 cumulative purification，通过噪声注入和反向扩散恢复干净表征，带理论恢复区域和收敛分析。
- **JAP**（2025）：multimodal joint adversarial purification，把视觉扩散去噪与净化后的语言线索形成互相增强闭环。
- **PromptGuard**（KBS 2026）：用 cross-modality modules（如 Q-Former）中的可学习 prompt 对齐 clean/adv 图像特征，属于轻量级 LVLM defense；报告最高 +32.8% 准确率、7.9% 推理开销。
- **NAP-Tuning / Neural Augmentor**（2025/2026）：TokenRefiner 直接做 feature-level purification，对视觉/文本 token 加轻量残差修正模块；但主要是 CLIP/VLM 分类与 prompt tuning 场景，不是 InstructBLIP 的 32 个 Q-Former query token。
- **Compressed Projectors security study**（Findings EMNLP 2025）：系统证明 Q-Former 这类 compressed projector 比 MLP projector 更脆弱，是攻击面而非防御方案。
- **IPGA / IPGA-R**（2025）：攻击侧工作，直接利用 Q-Former query outputs 做 targeted attack，其中 RQA 通过约束非目标 query 保持 clean 对应物来提升细粒度攻击；它证明 query outputs 是攻击可利用的关键中间表征，但不是 sanitizer。

结论：宽泛的“adversarial purification / feature purification / Q-Former cross-modality defense”已经有人做过。若要继续，不能把贡献写成“第一个提出 Q-Former 修复”；可行空白是更窄的 **detector-gated、query-token-level、paired Q restoration**，即只对检测为攻击的样本，在 \(32\times768\) 或 32×2048 query/projected token 上直接训练 \(g_\theta(Q_a)\to Q_c\)，并用 hook 在 LLM 读取前注入，同时验证 clean accuracy 不退化。

### 9.9.2 detector-aware adaptive attack

该方向也已经存在，而且与本项目高度相关：

- **Adversarial Gait / AdverStep**（NeurIPS 2026）：明确提出 white-box attacker 同时访问 victim VLM 和 detector；对 Nearside、PIP、Sharpness 的 detector score 可直接加到攻击损失中：
  \[
  L_{adapt-b}=\min(det(x)-\tau_b,0)+L_{CE}.
  \]
  论文直接报告 adaptive setting 下 PIP 等 defenses 可被绕过，并对比 adaptive attack 成功率和检测代价。
- **MirrorCheck**（2024/2026）：强 white-box adaptive attack，攻击目标同时诱导错误输出并最大化 original/regenerated embedding similarity；用 BPDA 处理离散文本、EoT 处理随机 T2I/encoder/OTU noise。Stochastic MirrorCheck 通过随机化防御管线抵抗 detector-aware attack。
- **ViTGuard**（2024）：虽然主要是 ViT 分类，但明确做 attention-aware detector 的 detector-aware adaptive attack，把 attention 与 CLS 距离加入 CW loss；说明 attention detector 的逃逸攻击范式已成熟。
- **GeoDetect / D3Adapter / SAW** 等 2024–2026 工作也包含 detector-aware PGD 或 stealth-aware 威胁模型。

结论：不能把“联合优化 VLM loss + detector score 的 detector-aware attack”作为全新攻击范式；这已是标准评测。但空白仍在：目前尚未看到针对 **PIP 的 irrelevant-probe attention SVM detector** 做系统 detector-aware attack 与防御闭环的独立工作，尤其没有结合 Q-Former query-token sanitizer 的方法。因此可做的不是“发明 detector-aware attack”，而是把它作为压力测试，验证新 sanitizer 是否在白盒 detector-aware threat model 下仍有效。

### 9.9.3 对两条主线的最终判断

- Q-Former sanitization：方向有但仍需显著差异化；重点必须从“purification”改为“检测触发的 query-token restoration + 不修改图像 + 不修改模型权重 + 跨 LLM 验证”。
- detector-aware attack：作为独立算法贡献不足；作为所提 sanitizer 的必要鲁棒性评测非常合适。
- **Q-Former query-token mediation 的原创性边界**：攻击通过污染 Q-Former/中间 projector 输出诱导 LLM，这已被 IPGA（2025）、Compressed Projectors 安全性研究（2025）等工作从攻击与架构安全角度提出。若仅声称“对抗效应主要体现在视觉 query token 而非 LLM 权重/文本分支”，属于已知或架构显然结论，不能作为论文主贡献；只有精确的因果 intervention、跨 LLM 复现、detector-gated token restoration 及其在 detector-aware 攻击下的鲁棒性组合，才可能形成新贡献。
- 若继续投稿，风险最高的是“已被 F3 / PromptGuard / AdverStep 覆盖”；必须把方法和实验设计成它们的差异组合，而不是单个概念重合。


---

## 9.10 Detector-gated Q-Former Sanitization 最小可行性验证（初步负结果）

### 9.10.1 目的与设计

为检验“在 Q-Former 输出表征层修复对抗样本”是否可行，构建最小闭环：

1. 使用 PGD 数据集 `data_5000` 中 train split 的成功攻击 paired 样本；
2. 使用缓存的 `visual_hidden`（768 维；是 Q-Former 32 个 query token 经池化后的单向量，**并非完整的 \(32\times768\) query token 序列**）训练 Ridge 映射 \(f_	heta: Q_a \mapsto Q_c\)；
3. 在 `language_projection` 的 forward hook 中，将预测的 \(Q_c\) 广播到 32 个视觉 query token，替换模型原本读取的视觉表征；
4. 在 val split 上比较：adv baseline、sanitizer 修复、oracle clean-Q 上界，以及干净图片不启用防御时的 VQA exact/semantic 准确率。

严格来说，该最小验证检验的是 **pooled 768-d visual hidden 的 paired restoration**，是完整 Q-Former sanitizer 的保守代理；它不能替代逐 query token 的 \(32\times768\) 映射。

### 9.10.2 结果（100 对 PGD val 样本）

| 指标 | 数值 |
|---|---:|
| 样本数 | 100 |
| 成功攻击样本数 | 96 |
| sanitizer 恢复率（宽松 exact/semantic） | **4.17%** |
| oracle clean-Q 恢复率（20 对子集） | **22.22%** |
| 干净图片准确率（未启用防御） | **100%** |

### 9.10.3 解释

- 预测的 pooled clean-Q 在 100 对上几乎没有恢复攻击答案，说明 **768-d pooled hidden 的 paired linear restoration 不足以修复视觉问答输出**。
- 20 对 oracle 对照中，即使直接注入该样本真实的 clean `visual_hidden`，恢复率也只有 22.22%。原因不是“clean 表征本身无效”，而是该向量由 `pool_hidden()` 对完整 \(32\times768\) query output 做 token 平均得到；广播同一个均值向量替代 32 个视觉 token 会抹掉位置/token 角色差异。此外，hook 在 `language_projection` 输出处返回 `F.linear(q, W, b)`，其中 \(q\) 来自已池化的 768-d hidden 经 `expand(32,-1)`，并不等于 Q-Former 的原始 32 个 query token。因此该 oracle 不是真正的 clean-Q oracle，不能把 4.17% 直接解释为“Q-Former sanitization 无效”。
- 当前结果最主要的价值是暴露了一个工程事实：`visual_hidden` 是 pooled 768-d 向量，不能等同于 \(32\times768\) 的 Q-Former query token 序列；完整验证必须先抽取并缓存逐 query token 的 \(Q\in\mathbb R^{32	imes768}\)，再训练逐 token 映射并在 `language_projection` 输入处替换。
- 因此，最小闭环目前是 **inconclusive / 负向工程信号**：它不支持继续扩大 pooled-hidden Ridge 实验；若要继续该方向，必须先实现真正的逐 query-token paired dataset。

### 9.10.4 下一步决策

1. 暂停 pooled-hidden sanitizer，不再扩大数据规模；
2. 若继续，优先实现 `extract_q_tokens.py`：从 Q-Former 输出抽取完整 \(32\times768\) query token，并建立 paired clean/adv 缓存。现有代码可直接改造：`pip/prelim/extract_features_explicit.py` 已取得 `fwd.qformer_outputs.last_hidden_state`，但保存前用 `q[0].mean(0)` 做了池化；`pip/prelim/causal_qformer_patch.py` 已包含逐 token 的 `language_projection` hook 与形状检查模式；
3. 在真实 token 级数据上重做：identity-preserving Ridge / 2-layer residual MLP / PCA-subspace denoiser；
4. 只有在 token 级 oracle 注入能显著恢复攻击答案后，才进入 detector-gated 与 detector-aware attack 评测。


---

## 9.11 完整 Q token 级因果干预与 learned restoration（当前结论）

### 9.11.1 真正 token 级 oracle（止损门槛，20 对）

为避免 9.10 中 pooled hidden 的粒度错配，新增：

- `pipbench/scripts/extract_q_tokens.py`：保存完整 \(Q\in\mathbb R^{32\times768}\)，不再做 `q[0].mean(0)`；
- `pipbench/scripts/q_token_oracle.py`：在 `language_projection` 的 forward pre-hook 中按原位置替换完整 32 个 query token。

20 对 PGD val / 18 对成功攻击结果：

| 条件 | 结果 |
|---|---:|
| oracle clean-Q 注入后恢复 clean answer | **100%** |
| clean 图注入 clean-Q 后保持 clean answer | **100%** |
| clean 图注入 adv-Q 后输出 adv answer | **90%** |
| 成功攻击样本数 | 18/20 |

这说明 token 级因果链非常强：攻击效应确实经由 Q-Former query token 传递给 LLM；在该层面做 oracle 替换可以完全恢复答案。但这一结论本身接近已有 IPGA/compressed-projector 工作的已知机制，不能作为主贡献。

### 9.11.2 Learned restoration（100/260 对训练，100 对验证）

新增 `pipbench/scripts/train_q_restorer.py`，训练共享 token-wise 映射 \(g_\theta(Q_a)\approx Q_c\)，比较：

- linear residual map；
- 2-layer residual MLP；
- 损失：paired MSE + identity preservation；额外试过 norm/pair-displacement 约束。

主要结果（100 对 val / 97 对成功攻击；恢复率是成功攻击样本中回到 clean answer 的比例）：

| 训练数据 | 模型 | 恢复率 |
|---|---|---:|
| 100 对 | linear | 10.64% |
| 100 对 | MLP | 6.38% |
| 260 对 | linear | **13.40%** |
| 260 对 | MLP | 8.25% |

表征误差分析显示，MLP 能降低 \(Q_a\to Q_c\) 的 MSE，但会降低 Q token 范数；增加范数/位移约束虽可保持尺度，却未提升答案恢复率。

### 9.11.3 判断

- **Oracle 成立**：token 级 clean-Q 注入 100% 恢复，说明机制链条成立；
- **Learned restoration 不成立**：即使扩大到 260 对训练，linear/MLP 恢复率仍只有 8–13%，接近随机或未修复水平；
- 因此，当前证据不支持继续做 detector-gated restoration 与 adaptive robustness。原因不是因果链不存在，而是从 \(Q_a\) 到 \(Q_c\) 的可学习映射在有限 paired 数据下不稳定，且 MSE 下降不转化为答案恢复。
- 该方向目前应被记录为：**强 oracle 因果证据 + 负向 learned restoration 结果**。它可以作为机制分析与诚实负结果，但不能作为原创 defense 算法主线。


---

## 10. 复现与文件索引

### 10.1 原始详细报告

- `pip/PRELIMINARY_RESULTS.md`：10 大节完整实验记录、表格与复现命令。

### 10.2 关键结果文件

| 内容 | 文件 |
|---|---|
| 小样本 SVM | `pip/prelim/data/svm/pilot_results.csv` |
| 5000 同攻击 | `pip/prelim/data_5000/svm/pilot_results.csv` |
| 5000 跨攻击 | `pip/prelim/data_cross_attack_5000/svm/cross_attack_results.csv` |
| 低基础率 | `pip/prelim/data_cross_attack_5000/svm/precision_at_ratio.csv` |
| 误报分析 | `pip/prelim/fp_analysis_5000/fp_summary.csv` |
| 漏检分析 | `pip/prelim/fn_analysis_5000/fn_summary.csv` |
| 指标选择 | `pip/prelim/metric_selection_5000/metric_selection.csv` |
| AutoAttack/UAP | `pip/prelim/new_attacks_5000/svm/new_attacks_results.csv` |
| CKA / 表征来源 | `pip/prelim/representation_analysis/results.json` |
| 因果 patching | `pip/prelim/qpatch/summary_all.json` |
| 多 probe 投票 | `pip/prelim/multiprobe_results/multiprobe_vote.json` |
| 改进打包 | `pip/prelim/improvement_bundle_results/improvement_bundle.json` |
| 交叉网格 | `pip/prelim/cross_attack_grid/cross_attack_grid.csv` |
| AIR | `pip/prelim/air_results/air_loao.csv` |
| 覆盖度 | `pip/prelim/subspace_results/partial_corr.json` 等 |
| 自适应网格 | `pip/prelim/adaptive_grid/summary.json` |
| pipbench 统一评测 | `pipbench/results/eval_svm.json` |
| NEARSIDE | `pipbench/results/nearside.json` |
| QAVA-like 冒烟 | `pipbench/results/qava_smoke/` |

### 10.3 核心代码

| 模块 | 文件 |
|---|---|
| 模型与特征 | `pip/models/InstructBlip.py` |
| 攻击实现 | `pip/attacks/` |
| 预实验脚本 | `pip/prelim/` |
| 统一 CLI | `pipbench/cli.py` |
| 统一评测 | `pipbench/scripts/eval_svm.py` |
| NEARSIDE | `pipbench/scripts/nearside.py` |
| QAVA-like | `pipbench/scripts/qava_attack.py` |
| 自动报告 | `pipbench/scripts/make_report.py` |

---

## 11. 局限与风险声明

1. **QAVA-like 未大规模验证**：目前只有 8 张冒烟，不能作为正式性能结论。
2. **部分阈值口径不同**：`tpr95` 与 `f1opt` 表格不可直接比较 TPR/FPR，只能比较 AUROC/AUCPR 这类阈值无关指标。
3. **攻击成功率有限**：PGD/CW 的 ASR 不是 100%，检测 AUROC 高不等于攻击强；FAB 等低范数攻击检测极难（AUROC≈0.57）。
4. **跨模型的 gait 证据仍有限**：Flan-T5-XL 已验证 attention Q bottleneck 的 R/I=1.000，但 self-target loss 的 R/I 不稳定，不能宣称跨 LLM 的完整 gait 通路。
5. **因果 patching 的负对照已补强但仍有边界**：Flan 上投影空间范数匹配与 clean-Q swap 已完成；全方向/top-8 的 attention 方向选择性 CI 仍跨 0。
6. **覆盖度结论已被部分证伪**：不能宣称“攻击方向覆盖度是独立预测器”。
7. **自适应攻击防御没有正向结果**：随机 probe、输入变换、多表征联合都失败；目前只适合作为“问题诊断型”项目，不是“解决方案型”项目。

---

## 12. 最终判断

从论文角度，当前结果不足以支撑“原创检测方法”类顶会投稿；从算法岗简历角度，这个项目已经具备四个高质量要素：

1. **系统实验**：5000 图像、7 种攻击、36 组自适应配置、多指标、多阈值协议。
2. **工程闭环**：统一 CLI、配置、指标、自动表格/图表、冒烟测试、README。
3. **机制深度**：Q-Former query → attention margin 的因果干预（R=I=1.000）。
4. **诚实判断**：明确哪些方向有效（多攻击训练、任一 probe 报警），哪些是假象（覆盖度、AIR、CRCD、多表征联合防御）。

补齐第 7.1 节的 P0 项并结合第 9 节的 gait 机制证据后，这个项目在面试中可以稳定讲 5–8 分钟，并能承受追问。

---

