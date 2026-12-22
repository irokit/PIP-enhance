# 复现与强化 PIP：面向 LVLM 对抗样本检测的多攻击训练与鲁棒性审计

> 课程项目论文稿
> 日期：2026-12-22
> 定位：研究生 AI 安全课程结课项目
> 内容范围：论文复现、系统评测、工程改进与安全边界分析
> 项目仓库：`PIP-enhance/`

---

## 摘要

大型视觉语言模型（LVLM）在图像问答和多模态推理任务中应用广泛，但图像上的微小对抗扰动能使模型给出错误答案。PIP（ACM MM 2024）使用无关 probe question 对应的 attention pattern 训练轻量 SVM，区分 clean 与 adversarial 图像。本文在 InstructBLIP-Vicuna-7B 上复现 PIP 主实验，得到 98.75% accuracy 和 98.50% adversarial recall，与原论文一致。

本文重点检查多攻击联合训练的作用。在四种攻击共有的 974 张测试图像上，PGD+CW 训练将 UAP 检测的 AUROC 从 0.9433 提升至 0.9805，TPR 从 0.6478 提升至 0.8029，FPR 从 0.0257 降至 0.0113。样本配比消融表明，主要收益来自攻击覆盖，单纯增加同类样本带来的增益很小。重新生成 AutoAttack/UAP 训练样本后，四类攻击联合训练的 UAP AUROC 为 0.9927，固定阈值 FPR 为 0.0082。Flan-T5-XL 实验显示，多攻击训练提高 UAP 召回的趋势可以迁移到另一种 LLM 后端，但阈值需要重新校准。

本文还用 detector-aware 白盒攻击检查安全边界。攻击者知道 detector 时，PIP Attention 的 AUROC 降至约 0.32–0.36，平均 evasion 率约 0.57。因此，评价 PIP 类检测器需要同时报告 AUROC、TPR、FPR、低基础率 precision、ASR 和 evasion；多攻击联合训练可以改善非自适应攻击下的检测效果，但不能单独构成鲁棒防御。

---

## 1. 引言

### 1.1 背景

LVLM 通常由视觉编码器、跨模态连接器和大语言模型组成，可用于 VQA、图像描述和视觉推理。已有研究表明，对输入图像加入人眼难以察觉的扰动，就能使 LVLM 输出错误答案。对抗样本检测因此成为 LVLM 安全部署中的一个基础问题。

LVLM 同时包含视觉与文本分支，检测时还需要控制额外推理成本，部分图像分类检测方法难以直接迁移。PIP 的做法是：对每张待测图像额外询问一个与任务无关的 yes/no probe question，读取 LLM 对 visual query token 的 attention pattern，再用线性 SVM 区分 clean 与 adversarial 样本。

### 1.2 研究问题

原论文已经证明 attention pattern 的可分性，并在跨数据集、跨攻击、跨模型和真实黑盒攻击上报告了较好结果。本文围绕四个问题展开：

- **RQ1：单攻击训练会造成多大的跨攻击缺口？** 本文在 PGD、C&W、AutoAttack 和 UAP 共有的测试图像上统一评测。
- **RQ2：多攻击训练的收益来自攻击覆盖，还是来自样本数量增加？** 本文比较单攻击、两类攻击联合以及不同样本配比。
- **RQ3：多攻击训练的收益能否迁移到另一种 LLM 后端？** 本文在 InstructBLIP-Flan-T5-XL 上重复基线与联合训练实验。
- **RQ4：高 AUROC 在 detector-aware 白盒攻击下是否仍然成立？** 本文评估攻击者知道 detector 时的 evasion 效果。

第 5.2 节回答 RQ1，第 5.3 节回答 RQ2，第 5.5 节回答 RQ3，第 5.6 节回答 RQ4。第 6.3 节用因果 patching 解释 attention 信号的上游来源。

### 1.3 贡献声明

本文的工作包括：

1. 复现 PIP 主实验，并验证其与原论文摘要一致的检测性能；
2. 构建 PGD / C&W / AutoAttack / UAP 的统一交叉评测协议，量化单攻击训练的跨攻击缺口；
3. 比较单攻击、多攻击与样本配比，区分攻击覆盖和样本数量增加的作用；
4. 在 Flan-T5-XL 上验证多攻击训练的跨模型趋势，并用 detector-aware 攻击检查安全边界；
5. 用 Q-Former 因果 patching 解释 attention 检测信号的来源，并整理可复现的 `pipbench` 实验流程。

---

## 2. 相关工作

### 2.1 LVLM 对抗攻击

常见图像模态攻击包括 FGSM、PGD、C&W、AutoAttack 与 UAP。针对 LVLM 的工作进一步利用跨模态对齐、prompt transfer 或 projector 中间表征提高攻击效果。DynVLA 在 vision-language connector 注入动态扰动，提升跨 MLLM transfer；QAVA 和 IPGA 利用 Q-Former query outputs 构造攻击；TCP 说明 compressed projector（如 Q-Former）比 uncompressed projector 更容易被攻击。这些工作说明 LVLM 的中间连接器是重要攻击面。

### 2.2 LVLM 对抗样本检测

PIP 使用无关 probe question 的 attention pattern 检测 LVLM 对抗样本，流程简单，训练 SVM 的成本较低。其检测信号来自模型内部 attention，在白盒 threat model 下可能受到影响。NEARSIDE 等方法使用单方向表征构造检测信号。本文选择 PIP 作为主要 baseline，因为其机制清楚，原论文也给出了完整的训练和评测流程。

### 2.3 跨攻击泛化与自适应攻击

对抗检测领域已有研究指出，单攻击训练容易依赖特定扰动模式，增加训练攻击种类通常有助于跨攻击泛化；在白盒 threat model 下，detector-aware attack 也会改变检测器的表现。本文将这两类问题放到 PIP 的统一评测中，补充原论文尚未覆盖的训练条件、跨模型结果和威胁模型。

---

## 3. 方法

### 3.1 PIP 检测流程

对图像 \(I\) 和固定 probe question \(Q_p\)，PIP 读取 LLM 在生成第一个 token 时对所有 visual query token 的 attention map：

\[
a(I,Q_p)\in\mathbb{R}^{L\times H\times 32},
\]

其中 \(L\) 为 LLM 层数，\(H\) 为 attention head 数，32 为 InstructBLIP 的 visual query token 数。原论文取每层最大 head 形成 1024 维特征，训练 SVM：

\[
h(a)=\mathbb{1}[w^\top a+b>0].
\]

在线检测时，对每张待测图像询问固定 probe question，提取 attention map 并由 SVM 判断是否对抗。

### 3.2 多攻击联合训练

原有训练划分只包含 PGD 和 C&W；AutoAttack/UAP 的训练集由本文重新生成。本文比较九种训练条件：

- PGD-only：3000 对；
- C&W-only：3000 对；
- PGD+CW：两种攻击各 3000 对；
- PGD+CW-equal：两种攻击各 1500 对；
- PGD+CW-2x：PGD 3000 对，C&W 6000 对；
- AutoAttack-only：3000 对；
- UAP-only：3000 对；
- AutoAttack+UAP：两种攻击各 3000 对；
- PGD+CW+AutoAttack+UAP：四种攻击各 3000 对。

联合训练将不同攻击生成的对抗样本与 clean 样本共同送入同一个 SVM。这些条件同时覆盖攻击种类与样本配比。原有 AutoAttack/UAP 缓存只覆盖公共测试集，直接用于训练会造成数据泄漏。因此，本文在不与公共测试集重叠的 3000 张训练图像上重新生成样本，并提取相同格式的 Q-Former 特征。特征结构和分类器保持不变。

### 3.3 阈值校准与评测协议

主实验采用统一协议：

- 阈值统一在 PGD validation split 上选取；
- 测试集为 PGD、C&W、AutoAttack、UAP 四种攻击共有的 974 张图像；
- 指标包括 AUROC、TPR、FPR、Precision@10:1 和 F1@10:1；
- 报告 tpr95 阈值下的固定阈值指标，完整 f1opt 结果见附录。

跨模型实验使用独立的 Flan-T5-XL 特征，阈值按原始 Flan 训练集中 PGD 样本的 95% TPR 校准。该协议与主实验不同，因此跨模型部分用于验证趋势，不直接比较两种后端的绝对检测性能。

### 3.4 Detector-aware 自适应攻击

为审计白盒威胁模型，攻击者同时优化 LLM 错误输出并压低 detector margin：

\[
\mathcal{L}_{\text{adv}}
=
\mathcal{L}_{\text{CE}}
-
\lambda D_{\text{det}}(x),
\]

其中 \(D_{\text{det}}\) 可以是 PIP Attention、Visual Hidden、Last Token Hidden 或三者联合。本文报告攻击后的 detector AUROC、ASR 与 evasion 率。

---

## 4. 实验设置

### 4.1 模型与数据

主模型为 InstructBLIP-Vicuna-7B。复现实验使用 COCO/VQAv2 风格数据，主复现为 1000 clean / 1000 adversarial 样本，不平衡子集为 1000 clean / 100 adversarial 样本。大规模评测使用 5000 图像集合，跨攻击统一网格使用四种攻击共有的 974 张测试图像。跨模型实验使用 InstructBLIP-Flan-T5-XL，其 attention 维度与 Vicuna-7B 不同，因此每种模型分别训练 detector。

### 4.2 攻击配置

| 攻击 | 配置 |
|---|---|
| PGD | \(\epsilon_\infty=8/255\)，step=\(2/255\)，8 步，优化 VQA generation loss |
| C&W | 12 次迭代，Adam 优化 perturbation，L2 惩罚 |
| AutoAttack | 项目内简化实现：APGD-CE + APGD-DLR + FAB，每张图 20 步 |
| UAP | 共享通用扰动，在少量训练图像上拟合后应用到训练集 |
| Adaptive | 10 步 PGD，\(\epsilon=8/255\)，联合优化 CE 与 detector score |

AutoAttack 是面向本项目的简化实现，不等同于官方 AutoAttack 完整实现。重新生成的 train/val 攻击样本中，AutoAttack 成功率为 52.4%，UAP 成功率为 10.2%。后者较低，会影响 UAP-only 训练的固定阈值误报。Flan-T5-XL 的阈值按该模型原始训练集中 PGD 样本的 95% TPR 校准；由于这是 proxy 划分，跨模型部分用于验证趋势，而非与 Vicuna-7B 做绝对性能比较。

### 4.3 指标

- AUROC：排序质量；
- TPR / FPR：固定阈值下的召回与误报；
- Precision@10:1：clean:adv = 10:1 低基础率下的精确率；
- ASR：攻击是否改变模型答案；
- Evasion：攻击成功且 detector 判为 clean 的比例。

---

## 5. 结果

### 5.1 PIP 主实验复现

在 1000 clean / 1000 adversarial 样本上，本文复现了原论文主结果：

| 设置 | Accuracy | Adv Recall |
|---|---:|---:|
| 本项目复现 | 98.75% | 98.50% |
| PIP 原论文 | 98.75% | 98.50% |

在 1000:100 不平衡设置下，adversarial recall 为 98.00%，precision 为 90.74%，与原论文摘要中的 “more than 98% recall and precision over 90%” 一致。

### 5.2 单攻击训练的跨攻击缺口（RQ1）

在 5000 图像规模上，PGD 训练的 PIP Attention detector 在不同攻击上的 AUROC 如下。图 1 将阈值无关排序质量和固定阈值指标分开呈现，以突出 C&W 与 UAP 上的跨攻击缺口。

| 测试攻击 | AUROC |
|---|---:|
| PGD | 0.9922 |
| C&W | 0.9611 |
| AutoAttack | 0.9953 |
| UAP | 0.9433 |

![图 1：PGD 训练 detector 的跨攻击 AUROC。虚线为 0.95 参考线；UAP 和 C&W 明显低于 PGD/AutoAttack。](pipbench/figures/fig1_cross_attack_gap.png)

PGD 和 AutoAttack 上检测接近饱和，C&W 与 UAP 明显更难。尤其在 UAP 上，固定阈值下 TPR 约 0.48–0.65，说明单攻击训练存在跨攻击缺口。

### 5.3 多攻击联合训练（RQ2）

#### 5.3.1 攻击覆盖与样本配比

表 1 汇总不同训练条件下 UAP 检测的关键指标。完整四攻击网格见附录 A.1。

**表 1：不同训练条件下的 UAP 检测结果（PIP Attention，tpr95）**

> 科研制表版见 `pipbench/figures/table1_training_conditions.png`；图 2 提供对应的可视化摘要。

| 训练条件 | AUROC | TPR | FPR | P@10:1 |
|---|---:|---:|---:|---:|
| PGD | 0.9433 | 0.6478 | 0.0257 | 0.7162 |
| C&W | 0.9826 | 0.8912 | 0.0390 | 0.6955 |
| PGD+CW | 0.9805 | 0.8029 | 0.0113 | 0.8767 |
| PGD+CW-equal | 0.9706 | 0.7977 | 0.0298 | 0.7282 |
| PGD+CW-2x | 0.9815 | 0.8244 | 0.0144 | 0.8515 |
| AutoAttack+UAP | 0.9945 | 0.9425 | 0.0226 | 0.8067 |
| 四类攻击联合 | 0.9927 | 0.8830 | 0.0082 | 0.9149 |

PGD+CW 将 UAP AUROC 从 0.9433 提升至 0.9805，TPR 从 0.6478 提升至 0.8029，FPR 从 0.0257 降至 0.0113。`PGD+CW-equal` 将总训练量压到与单攻击相同，UAP AUROC 降至 0.9706，FPR 升至 0.0298。`PGD+CW-2x` 只增加 C&W 样本，UAP AUROC 为 0.9815，比标准 PGD+CW 高 0.0010。

![图 2：不同训练条件下的 UAP 检测：(a) AUROC 排序质量；(b) tpr95 固定阈值下 TPR–FPR 权衡。样本量相同但覆盖不同的 PGD+CW-equal 明显弱于 PGD+CW-2x，说明主要收益来自攻击覆盖而非单纯增加同类样本。](pipbench/figures/fig2_training_conditions.png)

因此，增加 C&W 样本数量带来的增益很小；把总量压到和单攻击相同时，性能会下降。主要收益来自攻击覆盖，而不是简单堆样本。需要补充的是，C&W-only 的 UAP TPR 更高，但 FPR 也更高，说明单看 TPR 或 AUROC 都不足以判断部署效果。

#### 5.3.2 AutoAttack/UAP 作为训练攻击

表 2 给出新增训练条件的代表性结果，完整 16 行结果见附录 A.2。

**表 2：AutoAttack/UAP 训练的代表性结果（PIP Attention，tpr95）**

| 训练 → 测试 | AUROC | TPR | FPR | P@10:1 |
|---|---:|---:|---:|---:|
| AutoAttack → AutoAttack | 0.9969 | 0.9825 | 0.0370 | 0.7267 |
| AutoAttack → UAP | 0.9348 | 0.6509 | 0.0370 | 0.6378 |
| UAP → UAP | 0.9959 | 0.9928 | 0.1386 | 0.4174 |
| AutoAttack+UAP → C&W | 0.9818 | 0.8614 | 0.0226 | 0.7923 |
| AutoAttack+UAP → UAP | 0.9945 | 0.9425 | 0.0226 | 0.8067 |
| 四类联合 → C&W | 0.9873 | 0.8727 | 0.0082 | 0.9140 |
| 四类联合 → AutoAttack | 0.9977 | 0.9692 | 0.0082 | 0.9219 |
| 四类联合 → UAP | 0.9927 | 0.8830 | 0.0082 | 0.9149 |

AutoAttack-only 在其同攻击测试上达到 0.9969，但对 UAP 只有 0.9348。UAP-only 在 UAP 上达到 0.9959，但 FPR 为 0.1386，低基础率精度仅 0.4174。AutoAttack+UAP 和四类联合训练在保持较高 TPR 的同时降低了 FPR。这里的 FPR 改善出现在多攻击组合中，单用 AutoAttack 或 UAP 训练并没有同样效果。

#### 5.3.3 固定阈值下的误报

当 clean:adv = 10:1 时，即使 AUROC 较高，也可能出现大量误报。固定 TPR≈95% 时：

| 设置 | 方法 | FPR | Recall | Precision@10:1 |
|---|---|---:|---:|---:|
| PGD→PGD | PIP Attention | 0.027 | 0.945 | 0.778 |
| PGD→C&W | PIP Attention | 0.022 | 0.943 | 0.811 |
| C&W→PGD | PIP Attention | 0.045 | 0.931 | 0.674 |
| C&W→PGD | Last Token Hidden | 0.104 | 0.926 | 0.471 |

低基础率下，Last Token Hidden 的误报占告警可达 52.9%。因此，除 AUROC 外，还需要报告 FPR 与低基础率 precision。

### 5.4 特征融合消融

在 PGD 训练的 5000 图像实验中，Visual Hidden 与 Last Token Hidden 在 PGD 上与 PIP Attention 高度相关，融合方法只带来约 0.001–0.002 的 AUROC 增益。多攻击联合训练后，All Fusion 与 PIP Attention 在 UAP 上几乎持平（0.9808 vs 0.9805）。在联合训练条件下，PIP Attention 已捕获主要可分信号，额外 hidden 特征的收益有限。

### 5.5 跨模型泛化（RQ3）

InstructBLIP-Flan-T5-XL 与 Vicuna-7B 共用 ViT 视觉编码器和 Q-Former，但语言后端从 decoder-only 换成 encoder-decoder。由于 attention map 维度不同，两种模型分别训练 detector，不能直接迁移分类器权重。本文在 Flan-T5-XL 上比较 PGD-only 与多攻击联合训练，测试集保持不变。完整结果见附录 A.3。

**表 3：Flan-T5-XL 上 UAP 检测的关键指标**

> 图 3 以分组柱状图展示同一结果，便于比较“召回提升”与“固定阈值 FPR 上升”这两个同时出现的效应。

| 特征 | 训练 | AUROC | TPR | FPR | P@10:1 |
|---|---|---:|---:|---:|---:|
| Cross-attention | PGD-only | 0.8755 | 0.7347 | 0.1122 | 0.3956 |
| Cross-attention | 多攻击联合 | 0.8784 | 0.8061 | 0.2143 | 0.2734 |
| Q-Former visual hidden | PGD-only | 0.7883 | 0.6020 | 0.1429 | 0.2965 |
| Q-Former visual hidden | 多攻击联合 | 0.7991 | 0.6531 | 0.2041 | 0.2424 |
| Q projection last | PGD-only | 0.7377 | 0.5918 | 0.2653 | 0.1824 |
| Q projection last | 多攻击联合 | 0.7748 | 0.6633 | 0.2347 | 0.2203 |
| Vision encoder hidden | PGD-only | 0.9198 | 0.3061 | 0.0000 | 1.0000 |
| Vision encoder hidden | 多攻击联合 | 0.9569 | 0.4082 | 0.0000 | 1.0000 |

![图 3：Flan-T5-XL 上多攻击训练对 UAP 检测的影响。四种特征的 TPR 均提升，但 cross-attention 与 Q-Former visual hidden 的固定阈值 FPR 也上升，说明跨模型迁移时不能照搬阈值。](pipbench/figures/fig3_flan_cross_model.png)

多攻击联合训练提高了四种特征在 UAP 上的 TPR：cross-attention 从 0.7347 升至 0.8061，Q-Former visual hidden 从 0.6020 升至 0.6531，vision encoder hidden 从 0.3061 升至 0.4082。代价是统一阈值下 FPR 上升，例如 cross-attention 从 0.1122 升至 0.2143。因此，多攻击训练的召回收益可以迁移到另一种 LLM 后端，但阈值必须按模型和部署场景重新校准。

### 5.6 Detector-aware 自适应攻击边界（RQ4）

在白盒自适应攻击中，攻击者同时优化 CE 与 detector score。系统网格结果：

| 攻击目标 | \(\lambda\) | 目标 detector AUROC（\(\epsilon=4/8/12\)） | 平均 ASR | 平均 PIP evasion |
|---|---:|---|---:|---:|
| pip_attention | 1 | 0.356 / 0.329 / 0.351 | 0.625 | 0.573 |
| pip_attention | 5 | 0.358 / 0.319 / 0.346 | 0.625 | 0.573 |
| visual_hidden | 1 | 0.156 / 0.146 / 0.150 | 0.593 | 0.227 |
| last_token_hidden | 1 | 0.420 / 0.395 / 0.374 | 0.668 | 0.228 |
| joint | 1 | attention 0.356 / 0.379 / 0.352 | 0.588 | 0.531 |

![图 4：detector-aware 白盒攻击下的目标 detector AUROC、PIP evasion 与 ASR。PIP Attention 在受攻击后 AUROC 降至约 0.34，同时 evasion 接近 0.57。](pipbench/figures/fig4_adaptive_attack.png)

在本文测试的 threat model 中，detector margin 可被白盒攻击压低。PIP Attention 的 AUROC 降到约 0.32–0.36，平均 evasion 约 0.57。多攻击联合训练改善了非自适应攻击下的泛化；面对知道 detector 的白盒攻击，检测器仍表现出明显脆弱性。

---

## 6. 讨论

### 6.1 多攻击训练的本质

多攻击联合训练的收益主要来自训练攻击覆盖的增加。C&W 提供了不同于 PGD 的扰动模式。增加同类样本的边际收益较小：PGD+CW-2x 与标准 PGD+CW 在 UAP 上的 AUROC 分别为 0.9815 和 0.9805。加入 AutoAttack 和 UAP 后，UAP 检测进一步提高；组合训练条件下的固定阈值 FPR 也较低。单用 AutoAttack 或 UAP 训练则会产生较高 FPR，不能把组合训练的误报表现归因于任意单攻击。

### 6.2 高 AUROC 不等于安全部署

本文结果体现了三个层面的差异：

1. 同攻击 AUROC 高，不代表跨攻击 TPR 高；
2. 平衡数据集上的高 precision，不代表低基础率下仍可用；
3. 非自适应攻击下高 AUROC，不代表 detector-aware 攻击下仍可靠。

因此，AI 安全评估应同时报告 AUROC、TPR、FPR、低基础率 precision、ASR 与 evasion。

### 6.3 Q-Former 中的信号来源

为解释 PIP attention 信号的来源，本文补充了 Q-Former visual query 的因果 patching 实验。实验采用四条件设置：clean、adversarial、restore（adversarial 图像 + clean Q）、induce（clean 图像 + adversarial Q）。恢复率为 \(R=(M_{\mathrm{restore}}-M_{\mathrm{adv}})/(M_{\mathrm{clean}}-M_{\mathrm{adv}})\)，诱发率为 \(I=(M_{\mathrm{induce}}-M_{\mathrm{clean}})/(M_{\mathrm{adv}}-M_{\mathrm{clean}})\)，其中 \(M\) 为 PIP attention margin。

在 InstructBLIP-Vicuna-7B 上，对 100 对 clean/adversarial 样本进行交换后，attention margin 的 \(R\) 与 \(I\) 均为 1.000。50 对范数匹配对照得到 attention 的 \(R=0.990\)、\(I=1.022\)，说明该效应主要来自 Q 的方向与内容，不只来自范数变化。在 InstructBLIP-Flan-T5-XL 上，100 对样本的 attention margin 同样满足 \(R=I=1.000\)。完全交换 Q 会带来精确的恢复与诱发结果，因此该实验带有 sanity check 性质；它支持 Q-Former visual query 是 attention 检测信号的上游载体，但不排除其他中间表征也携带攻击信息。

### 6.4 研究问题回扣

- RQ1：单攻击训练在 C&W 和 UAP 上存在明显跨攻击缺口，UAP 上 PGD-only 的 TPR 仅 0.6478。
- RQ2：多攻击组合优于单纯增加同类样本。四类联合训练在 UAP 上达到 0.9927 AUROC 和 0.0082 FPR，但不同组合的误报表现有差异。
- RQ3：Flan-T5-XL 上多攻击训练同样提高 UAP TPR，但 FPR 上升，说明收益趋势可迁移，阈值不能照搬。
- RQ4：detector-aware 白盒攻击将 PIP Attention 的 AUROC 压低至约 0.32–0.36，说明多攻击训练不等同于鲁棒防御。

### 6.5 局限性

- AutoAttack 使用项目内的简化实现，不等同于官方完整 AutoAttack；
- AutoAttack/UAP 训练样本由本文重新生成，未穷尽攻击参数与组合；UAP 训练攻击成功率只有 10.2%，可能影响 UAP-only 的 FPR；
- 跨模型实验的基线训练集为 300/100 对，阈值协议与主实验不同；
- 自适应攻击使用白盒威胁模型，未覆盖真实灰盒攻击；
- 检测器仍依赖一次额外 probe inference，未形成 purification 或模型级防御闭环。

---

## 7. 结论

本文得到三点结论。第一，PIP 主实验可以在本项目环境中复现，但 PGD-only detector 对 C&W 和 UAP 的跨攻击检测存在缺口。第二，多攻击联合训练能够提升跨攻击检测：PGD+CW 将 UAP AUROC 从 0.9433 提升至 0.9805，四类攻击联合训练达到 0.9927，固定阈值 FPR 为 0.0082；样本配比消融说明主要收益来自攻击覆盖，而非单纯增加同类样本。第三，这种训练收益在 Flan-T5-XL 上表现为 UAP TPR 提升，但阈值需要重新校准。

另一方面，detector-aware 白盒攻击可将 PIP Attention 的 AUROC 压低至约 0.32–0.36。多攻击联合训练适合作为跨攻击检测的工程改进，但部署安全仍需结合 FPR、低基础率 precision、ASR、evasion 与具体 threat model 单独评估。

---

## 参考文献

1. Zhang et al. PIP: Detecting Adversarial Examples in Large Vision-Language Models via Attention Patterns of Irrelevant Probe Questions. ACM MM 2024. DOI: 10.1145/3664647.3685510.
2. Madry et al. Towards Deep Learning Models Resistant to Adversarial Attacks. ICLR 2018. arXiv:1706.06083.
3. Carlini & Wagner. Towards Evaluating the Robustness of Neural Networks. IEEE S&P 2017. DOI: 10.1109/SP.2017.41.
4. Croce & Hein. Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks. ICML 2020.
5. Moosavi-Dezfooli et al. Universal Adversarial Perturbations. CVPR 2017.
6. Dai et al. InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning. NeurIPS 2023.
7. Li et al. BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models. ICML 2023.
8. Dong et al. How Robust Is Google’s Bard to Adversarial Image Attacks? arXiv:2309.11751, 2023.
9. Zhang et al. Improving Adversarial Transferability in MLLMs via Dynamic Vision-Language Alignment Attack. 2025.
10. QAVA: Query-Agnostic Visual Attack to Large Vision-Language Models. 2025.
11. IPGA: Enhancing Targeted Adversarial Attacks on LVLMs via Intermediate Projector. 2025.
12. The Security Threat of Compressed Projectors in Large Vision-Language Models. EMNLP Findings 2025.

---

## 附录

### A.1 Vicuna-7B 九种训练条件的完整交叉网格

以下为 PGD、C&W、AutoAttack、UAP 四种测试攻击上的完整 PIP Attention 结果（tpr95）：

| 训练 | 测试 | AUROC | TPR | FPR | P@10:1 |
|---|---|---:|---:|---:|---:|
| PGD | PGD | 0.9921 | 0.9435 | 0.0257 | 0.7861 |
| PGD | C&W | 0.9624 | 0.7782 | 0.0257 | 0.7520 |
| PGD | AutoAttack | 0.9953 | 0.9661 | 0.0257 | 0.7901 |
| PGD | UAP | 0.9433 | 0.6478 | 0.0257 | 0.7162 |
| C&W | PGD | 0.9913 | 0.9446 | 0.0390 | 0.7077 |
| C&W | C&W | 0.9874 | 0.9240 | 0.0390 | 0.7031 |
| C&W | AutoAttack | 0.9854 | 0.9374 | 0.0390 | 0.7061 |
| C&W | UAP | 0.9826 | 0.8912 | 0.0390 | 0.6955 |
| PGD+CW | PGD | 0.9957 | 0.9425 | 0.0113 | 0.8930 |
| PGD+CW | C&W | 0.9870 | 0.8912 | 0.0113 | 0.8875 |
| PGD+CW | AutoAttack | 0.9969 | 0.9661 | 0.0113 | 0.8953 |
| PGD+CW | UAP | 0.9805 | 0.8029 | 0.0113 | 0.8767 |
| PGD+CW-equal | PGD | 0.9908 | 0.9333 | 0.0298 | 0.7581 |
| PGD+CW-equal | C&W | 0.9821 | 0.8830 | 0.0298 | 0.7478 |
| PGD+CW-equal | AutoAttack | 0.9938 | 0.9600 | 0.0298 | 0.7633 |
| PGD+CW-equal | UAP | 0.9706 | 0.7977 | 0.0298 | 0.7282 |
| PGD+CW-2x | PGD | 0.9954 | 0.9476 | 0.0144 | 0.8683 |
| PGD+CW-2x | C&W | 0.9878 | 0.9127 | 0.0144 | 0.8639 |
| PGD+CW-2x | AutoAttack | 0.9957 | 0.9641 | 0.0144 | 0.8703 |
| PGD+CW-2x | UAP | 0.9815 | 0.8244 | 0.0144 | 0.8515 |

完整 CSV 与 JSON 文件见 `pipbench/results/extension_experiments/kept/extended_training_grid/`，其中包含 f1opt 阈值与 All_fusion 配置。

### A.2 AutoAttack/UAP 及四类攻击联合训练完整结果

以下为新增四种训练条件在四种测试攻击上的完整 PIP Attention 结果（tpr95）：

| 训练 | 测试 | AUROC | TPR | FPR | P@10:1 |
|---|---|---:|---:|---:|---:|
| AutoAttack | PGD | 0.9910 | 0.9507 | 0.0370 | 0.7201 |
| AutoAttack | C&W | 0.9477 | 0.7300 | 0.0370 | 0.6639 |
| AutoAttack | AutoAttack | 0.9969 | 0.9825 | 0.0370 | 0.7267 |
| AutoAttack | UAP | 0.9348 | 0.6509 | 0.0370 | 0.6378 |
| UAP | PGD | 0.9623 | 0.9374 | 0.1386 | 0.4034 |
| UAP | C&W | 0.9741 | 0.9507 | 0.1386 | 0.4069 |
| UAP | AutoAttack | 0.9227 | 0.9014 | 0.1386 | 0.3941 |
| UAP | UAP | 0.9959 | 0.9928 | 0.1386 | 0.4174 |
| AutoAttack+UAP | PGD | 0.9950 | 0.9466 | 0.0226 | 0.8074 |
| AutoAttack+UAP | C&W | 0.9818 | 0.8614 | 0.0226 | 0.7923 |
| AutoAttack+UAP | AutoAttack | 0.9972 | 0.9784 | 0.0226 | 0.8124 |
| AutoAttack+UAP | UAP | 0.9945 | 0.9425 | 0.0226 | 0.8067 |
| PGD+CW+AutoAttack+UAP | PGD | 0.9965 | 0.9425 | 0.0082 | 0.9198 |
| PGD+CW+AutoAttack+UAP | C&W | 0.9873 | 0.8727 | 0.0082 | 0.9140 |
| PGD+CW+AutoAttack+UAP | AutoAttack | 0.9977 | 0.9692 | 0.0082 | 0.9219 |
| PGD+CW+AutoAttack+UAP | UAP | 0.9927 | 0.8830 | 0.0082 | 0.9149 |

完整文件见 `pipbench/results/extension_experiments/kept/four_attack_training_grid/`。

### A.3 Flan-T5-XL 跨模型完整结果

基线 detector 在四种测试攻击上的完整结果：

| 特征 | 攻击 | AUROC | TPR | FPR | P@10:1 |
|---|---|---:|---:|---:|---:|
| Cross-attention | PGD | 0.9380 | 0.9000 | 0.1100 | 0.4500 |
| Cross-attention | C&W | 0.8811 | 0.7975 | 0.1725 | 0.3162 |
| Cross-attention | AutoAttack | 0.9605 | 0.9388 | 0.1122 | 0.4554 |
| Cross-attention | UAP | 0.8755 | 0.7347 | 0.1122 | 0.3956 |
| Q-Former visual hidden | PGD | 0.9345 | 0.8600 | 0.1500 | 0.3644 |
| Q-Former visual hidden | C&W | 0.8654 | 0.7550 | 0.1675 | 0.3107 |
| Q-Former visual hidden | AutoAttack | 0.9691 | 0.9388 | 0.1429 | 0.3966 |
| Q-Former visual hidden | UAP | 0.7883 | 0.6020 | 0.1429 | 0.2965 |
| Q projection last | PGD | 0.9173 | 0.8900 | 0.2700 | 0.2479 |
| Q projection last | C&W | 0.8411 | 0.7825 | 0.3025 | 0.2055 |
| Q projection last | AutoAttack | 0.9595 | 0.9592 | 0.2653 | 0.2655 |
| Q projection last | UAP | 0.7377 | 0.5918 | 0.2653 | 0.1824 |
| Vision encoder hidden | PGD | 0.9967 | 0.9200 | 0.0100 | 0.9020 |
| Vision encoder hidden | C&W | 0.9824 | 0.7700 | 0.0025 | 0.9686 |
| Vision encoder hidden | AutoAttack | 0.9984 | 0.9490 | 0.0000 | 1.0000 |
| Vision encoder hidden | UAP | 0.9198 | 0.3061 | 0.0000 | 1.0000 |

多攻击联合训练后的完整结果：

| 特征 | 攻击 | AUROC | TPR | FPR | P@10:1 |
|---|---|---:|---:|---:|---:|
| Cross-attention | PGD | 0.9493 | 0.9500 | 0.2100 | 0.3115 |
| Cross-attention | C&W | 0.8987 | 0.8400 | 0.2300 | 0.2675 |
| Cross-attention | AutoAttack | 0.9498 | 0.9592 | 0.2143 | 0.3092 |
| Cross-attention | UAP | 0.8784 | 0.8061 | 0.2143 | 0.2734 |
| Q-Former visual hidden | PGD | 0.9381 | 0.9000 | 0.2100 | 0.3000 |
| Q-Former visual hidden | C&W | 0.8550 | 0.8000 | 0.2500 | 0.2424 |
| Q-Former visual hidden | AutoAttack | 0.9658 | 0.9490 | 0.2041 | 0.3174 |
| Q-Former visual hidden | UAP | 0.7991 | 0.6531 | 0.2041 | 0.2424 |
| Q projection last | PGD | 0.9333 | 0.9200 | 0.2400 | 0.2771 |
| Q projection last | C&W | 0.8672 | 0.8000 | 0.2900 | 0.2162 |
| Q projection last | AutoAttack | 0.9705 | 0.9796 | 0.2347 | 0.2945 |
| Q projection last | UAP | 0.7748 | 0.6633 | 0.2347 | 0.2203 |
| Vision encoder hidden | PGD | 0.9974 | 0.9000 | 0.0000 | 1.0000 |
| Vision encoder hidden | C&W | 0.9950 | 0.8900 | 0.0000 | 1.0000 |
| Vision encoder hidden | AutoAttack | 0.9961 | 0.9184 | 0.0000 | 1.0000 |
| Vision encoder hidden | UAP | 0.9569 | 0.4082 | 0.0000 | 1.0000 |

完整 JSON 文件见 `pipbench/results/flan_t5_xl_detectors_metrics/summary.json` 与 `pipbench/results/flan_t5_xl_detectors_multiattn_metrics/summary.json`。

### A.4 文件索引

- `pip/repro/REPRO_REPORT.md`：PIP 主复现结果；
- `pip/PRELIMINARY_RESULTS.md` §10.8：多攻击联合训练完整交叉网格；
- `RESEARCH_REPORT.md` §4.4：低基础率精确率；
- `RESEARCH_REPORT.md` §4.9：detector-aware 自适应攻击；
- `RESEARCH_REPORT.md` §4.10：Q-Former 因果 patching；
- `pipbench/results/causal_patching.csv`：Vicuna-7B 因果 patching 结果；
- `pipbench/results/qpatch_flan_t5_xl_100/qpatch_flan_log.json`：Flan-T5-XL 因果 patching 结果。
