# 复现与强化 PIP：面向 LVLM 对抗样本检测的多攻击训练与鲁棒性审计

> 课程项目论文稿 / 重构版  
> 日期：2026-12-21  
> 定位：研究生 AI 安全课程结课项目  
> 内容范围：论文复现、系统评测、工程改进与安全边界分析  
> 代码与结果目录：`/home/u2026111793/C3D`

---

## 摘要

大型视觉语言模型（LVLM）在图像问答和多模态推理任务中应用广泛，但图像上的微小对抗扰动能使模型给出错误答案。PIP（ACM MM 2024）提出了一种轻量检测方法：向模型输入一张无关 probe question（如 “Is there a clock?”），根据 LLM 对 visual query token 的 attention pattern 训练线性 SVM，区分 clean 与 adversarial 图像。本文在 InstructBLIP-Vicuna-7B 上复现了 PIP 的主实验。在 1000 clean / 1000 adversarial 样本上，检测 accuracy 为 98.75%，adv recall 为 98.50%；在 1000:100 设置下，recall 为 98.00%，precision 为 90.74%。这些结果与原论文摘要中的指标一致。

原 PIP 主要使用 PGD 样本训练 SVM，测试阶段虽包含 C&W、跨数据集和不同扰动强度，但未系统比较多攻击联合训练对未知攻击检测的影响。本文在 PGD、C&W、AutoAttack、UAP 四种攻击共有的 974 张测试图像上构建交叉评测，并在 PGD validation split 上统一校准阈值，比较 PGD、C&W 与 PGD+CW 三种训练条件。PGD+CW 训练提高了对 UAP 和 C&W 的检测效果：UAP 上 PIP Attention 的 AUROC 从 0.9433 升至 0.9805，TPR 从 0.6478 升至 0.8029，FPR 从 0.0257 降至 0.0113；C&W 上 AUROC 从 0.9624 升至 0.9870。

本文还用 detector-aware 白盒攻击检查检测器的安全边界。在攻击者知道 detector 并优化绕过目标时，PIP Attention 的 AUROC 降至约 0.32–0.36，平均 evasion 率约 0.57。总体来看，多攻击联合训练能改善 PIP 的跨攻击检测效果；同时，高 AUROC 需要结合自适应攻击、低基础率和 ASR 一并解释，才能判断检测器的实际安全价值。

---

## 1. 引言

### 1.1 背景

LVLM 通常由视觉编码器、跨模态连接器和大语言模型组成，可用于 VQA、图像描述和视觉推理。已有研究表明，对输入图像加入人眼难以察觉的扰动，就能使 LVLM 输出错误答案。对抗样本检测因此成为 LVLM 安全部署中的一个基础问题。

LVLM 的结构比图像分类模型更复杂，包含视觉与文本两个分支，检测时也需要控制额外推理成本，因此部分图像分类检测方法难以直接迁移。PIP 的做法是：对每张待测图像额外询问一个与任务无关的 yes/no probe question，读取 LLM 对 visual query token 的 attention pattern，再用线性 SVM 区分 clean 与 adversarial 样本。

### 1.2 本文关注的问题

原论文证明了该 attention pattern 的可分性，并在跨数据集、跨攻击、跨模型和真实黑盒攻击上报告了较好结果。本文进一步检查两个训练与评测问题：

1. **单攻击训练是否限制跨攻击泛化？**  
   原论文主要使用 PGD 训练 SVM，再测试 C&W 等攻击。多攻击联合训练是否能提高未知攻击检测仍未被系统研究。

2. **高 AUROC 是否意味着鲁棒防御？**  
   在白盒攻击者知道 detector 并优化 evasion 目标时，内部 attention detector 是否仍然可靠？

本文围绕这两个问题展开，目标是形成一个适合 AI 安全课程项目的完整小研究：复现、发现缺口、提出改进、系统评估、讨论边界。

### 1.3 贡献声明

本文的工作包括：

1. 复现 PIP 主实验，并验证其与原论文摘要一致的检测性能；
2. 构建 PGD / C&W / AutoAttack / UAP 的统一交叉评测协议，量化单攻击训练的跨攻击缺口；
3. 引入 PGD+CW 多攻击联合训练，证明其对 UAP 与 C&W 泛化的稳定提升；
4. 通过 detector-aware 自适应攻击揭示该检测器的部署边界；
5. 将所有实验整理为可复现的 `pipbench` 流程，统一配置、指标、阈值和结果文件。

---

## 2. 相关工作

### 2.1 LVLM 对抗攻击

常见图像模态攻击包括 FGSM、PGD、C&W、AutoAttack 与 UAP。针对 LVLM 的工作进一步利用跨模态对齐、prompt transfer 或 projector 中间表征提高攻击效果。DynVLA 通过在 vision-language connector 注入动态扰动提升跨 MLLM transfer；QAVA 和 IPGA 利用 Q-Former query outputs 构造攻击；TCP 系统证明 compressed projector（如 Q-Former）相较 uncompressed projector 更容易被攻击。这些工作说明 LVLM 的中间连接器是重要攻击面。

### 2.2 LVLM 对抗样本检测

PIP 使用无关 probe question 的 attention pattern 检测 LVLM 对抗样本，流程简单，训练 SVM 的成本较低。其检测信号来自模型内部 attention，在白盒 threat model 下可能受到影响。NEARSIDE 等方法则使用单方向表征构造检测信号。本文选择 PIP 作为主要 baseline，因为其机制清楚，原论文也给出了完整的训练和评测流程。

### 2.3 跨攻击泛化与自适应攻击

对抗检测领域已有研究指出，单攻击训练容易依赖特定扰动模式，增加训练攻击种类通常有助于跨攻击泛化；在白盒 threat model 下，detector-aware attack 也会改变检测器的表现。本文将这两类问题放到 PIP 的统一评测中，补充原论文尚未覆盖的训练条件和威胁模型。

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

原 PIP 主要使用 PGD 生成训练用对抗样本。本文比较三种训练条件：

- PGD-only；
- C&W-only；
- PGD+CW 联合训练。

联合训练将两种攻击生成的对抗样本与 clean 样本共同送入同一个 SVM：

\[
\mathcal{D}_{\text{train}}
=
\mathcal{D}_{\text{clean}}
\cup
\mathcal{D}_{\text{adv}}^{\text{PGD}}
\cup
\mathcal{D}_{\text{adv}}^{\text{CW}}.
\]

我们不改变特征结构和分类器，只改变训练攻击覆盖，以便公平评估“攻击多样性”本身的作用。

### 3.3 统一阈值校准

跨攻击比较必须避免用测试攻击调阈值。本文采用统一协议：

- 训练条件：PGD / C&W / PGD+CW；
- 阈值校准：统一在 PGD validation split 上选取；
- 测试集：PGD、C&W、AutoAttack、UAP 四种攻击共有的 974 张图像；
- 指标：AUROC、TPR、FPR、Precision@10:1、F1@10:1。

该协议保证所有单元格在同一阈值口径下可比。

### 3.4 Detector-aware 自适应攻击

为审计白盒威胁模型，攻击者在优化 LLM 错误输出的同时压低 detector margin：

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

主模型为 InstructBLIP-Vicuna-7B。复现实验使用 COCO/VQAv2 风格数据，主复现为 1000 clean / 1000 adversarial 样本，不平衡子集为 1000 clean / 100 adversarial 样本。大规模评测使用 5000 图像集合，跨攻击统一网格使用四种攻击共有的 974 张测试图像。

### 4.2 攻击配置

| 攻击 | 配置 |
|---|---|
| PGD | \(\epsilon_\infty=8/255\)，step=\(2/255\)，8 步，优化 VQA generation loss |
| C&W | 12 次迭代，Adam 优化 perturbation，L2 惩罚 |
| AutoAttack | APGD-CE + APGD-DLR + FAB 集成 |
| UAP | 共享通用扰动 |
| Adaptive | 10 步 PGD，\(\epsilon=8/255\)，联合优化 CE 与 detector score |

### 4.3 指标

- AUROC：排序质量；
- TPR / FPR：固定阈值下的召回与误报；
- Precision@10:1：clean:adv = 10:1 低基础率下的精确率；
- ASR：攻击是否改变模型答案；
- Evasion：攻击成功且 detector 判为 clean 的比例。

---

## 5. 结果

### 5.1 PIP 主实验复现

在 1000 clean / 1000 adversarial 样本上，我们复现了原论文主结果：

| 设置 | Accuracy | Adv Recall |
|---|---:|---:|
| 本项目复现 | 98.75% | 98.50% |
| PIP 原论文 | 98.75% | 98.50% |

在 1000:100 不平衡设置下，本项目得到：

- adversarial recall：98.00%
- precision：90.74%

这与原论文摘要 “more than 98% recall and precision over 90%” 一致。说明 PIP 主实验在本项目环境中成功复现。

### 5.2 单攻击训练的跨攻击缺口

在 5000 图像规模上，PGD 训练的 PIP Attention detector 在不同攻击上的 AUROC 如下：

| 测试攻击 | AUROC |
|---|---:|
| PGD | 0.9922 |
| C&W | 0.9611 |
| AutoAttack | 0.9953 |
| UAP | 0.9433 |

PGD 和 AutoAttack 上检测接近饱和，但 C&W 与 UAP 明显更难。尤其在 UAP 上，固定阈值下 TPR 约 0.48–0.65，说明单攻击训练存在泛化缺口。

### 5.3 多攻击联合训练提升跨攻击检测

在 974 张公共测试图像和统一 PGD-val 阈值校准下，PIP Attention 的结果如下：

| 训练 | 测试 | AUROC | TPR | FPR | P@10:1 |
|---|---|---:|---:|---:|---:|
| PGD | PGD | 0.9921 | 0.9425 | 0.0257 | 0.7860 |
| PGD | C&W | 0.9624 | 0.7803 | 0.0257 | 0.7525 |
| PGD | UAP | 0.9433 | 0.6478 | 0.0257 | 0.7162 |
| C&W | UAP | 0.9826 | 0.8912 | 0.0390 | 0.6955 |
| PGD+CW | PGD | 0.9957 | 0.9425 | 0.0113 | 0.8930 |
| PGD+CW | C&W | 0.9870 | 0.8912 | 0.0113 | 0.8875 |
| PGD+CW | UAP | 0.9805 | 0.8029 | 0.0113 | 0.8767 |

实验读数：

1. PGD+CW 将 UAP AUROC 从 0.9433 提升到 0.9805；
2. UAP TPR 从 0.6478 提升到 0.8029；
3. UAP FPR 从 0.0257 降到 0.0113；
4. PGD→C&W 的 AUROC 从 0.9624 提升到 0.9870；
5. C&W-only 对 UAP 的 TPR 更高（0.8912），但 FPR 也更高（0.0390），低基础率精度较差。

在该实验设置下，增加训练攻击种类提高了检测器的跨攻击表现，同时降低了固定阈值下的 FPR。

### 5.4 低基础率下的误报问题

当 clean:adv = 10:1 时，即使 AUROC 较高，也可能出现大量误报。固定 TPR≈95% 时：

| 设置 | 方法 | FPR | Recall | Precision@10:1 |
|---|---|---:|---:|---:|
| PGD→PGD | PIP Attention | 0.027 | 0.945 | 0.778 |
| PGD→C&W | PIP Attention | 0.022 | 0.943 | 0.811 |
| C&W→PGD | PIP Attention | 0.045 | 0.931 | 0.674 |
| C&W→PGD | Last Token Hidden | 0.104 | 0.926 | 0.471 |

低基础率下，Last Token Hidden 的误报占告警可达 52.9%。PIP Attention 的 precision 为 0.674–0.811，也低于高基础率实验中的数值。因此，除 accuracy 和 AUROC 外，还需要报告低基础率 precision 与 FPR。

### 5.5 Attention 与多特征融合

在 PGD 训练的 5000 图像实验中，Visual Hidden 与 Last Token Hidden 在 PGD 上与 PIP Attention 高度相关，融合方法只带来约 0.001–0.002 的 AUROC 增益。多攻击联合训练后，All Fusion 与 PIP Attention 在 UAP 上几乎持平（0.9808 vs 0.9805）。这说明在联合训练条件下，PIP Attention 已捕获主要可分信号，额外 hidden 特征的收益有限。

### 5.6 Detector-aware 自适应攻击边界

在白盒自适应攻击中，攻击者同时优化 CE 与 detector score。系统网格结果：

| 攻击目标 | \(\lambda\) | 目标 detector AUROC（\(\epsilon=4/8/12\)） | 平均 ASR | 平均 PIP evasion |
|---|---:|---|---:|---:|
| pip_attention | 1 | 0.356 / 0.329 / 0.351 | 0.625 | 0.573 |
| pip_attention | 5 | 0.358 / 0.319 / 0.346 | 0.625 | 0.573 |
| visual_hidden | 1 | 0.156 / 0.146 / 0.150 | 0.593 | 0.227 |
| last_token_hidden | 1 | 0.420 / 0.395 / 0.374 | 0.668 | 0.228 |
| joint | 1 | attention 0.356 / 0.379 / 0.352 | 0.588 | 0.531 |

在本文测试的 threat model 中，detector margin 可被白盒攻击压低。PIP Attention 的 AUROC 降到约 0.32–0.36，平均 evasion 约 0.57。多攻击联合训练改善了非自适应攻击下的泛化；面对知道 detector 的白盒攻击，检测器仍表现出明显脆弱性。

---

## 6. 讨论

### 6.1 多攻击训练的本质

多攻击联合训练的收益来自训练攻击覆盖的增加。C&W 与 UAP 提供了不同于 PGD 的扰动模式，使 SVM 学到跨攻击更稳定的 attention 特征。本文只调整训练数据组成，没有改变特征定义或分类器结构。

### 6.2 高 AUROC 不等于安全部署

本文结果体现了三个层面的差异：

1. 同攻击 AUROC 高，不代表跨攻击 TPR 高；
2. 平衡数据集上的高 precision，不代表低基础率下仍可用；
3. 非自适应攻击下高 AUROC，不代表 detector-aware 攻击下仍可靠。

因此，AI 安全评估应同时报告 AUROC、低基础率 precision、FPR、ASR 与 evasion。

### 6.3 Q-Former 中的信号来源

为解释 PIP attention 信号的来源，本文补充了 Q-Former visual query 的因果 patching 实验。实验采用四条件设置：clean、adversarial、restore（adversarial 图像 + clean Q）、induce（clean 图像 + adversarial Q）。恢复率为 \(R=(M_{\mathrm{restore}}-M_{\mathrm{adv}})/(M_{\mathrm{clean}}-M_{\mathrm{adv}})\)，诱发率为 \(I=(M_{\mathrm{induce}}-M_{\mathrm{clean}})/(M_{\mathrm{adv}}-M_{\mathrm{clean}})\)，其中 \(M\) 为 PIP attention margin。

在 InstructBLIP-Vicuna-7B 上，对 100 对 clean/adversarial 样本进行交换后，attention margin 的 \(R\) 与 \(I\) 均为 1.000。50 对范数匹配对照得到 attention 的 \(R=0.990\)、\(I=1.022\)，说明该效应主要来自 Q 的方向与内容，不只是范数变化。在 InstructBLIP-Flan-T5-XL 上，100 对样本的 attention margin 同样满足 \(R=I=1.000\)。这些结果表明，PIP 读取到的 attention 异常可以由 Q-Former visual query 的 clean/adversarial 状态搬运，Q-Former bottleneck 是这一检测信号的上游载体。该实验用于解释信号来源。实验本身没有改变本文的检测器结构或训练协议。



### 6.4 局限性

- 主实验集中在 InstructBLIP-Vicuna-7B；
- 多攻击训练主要比较 PGD、C&W，未穷尽所有攻击组合；
- 自适应攻击使用白盒威胁模型，未覆盖真实灰盒攻击；
- 检测器仍依赖一次额外 probe inference；
- 未形成 purification 或模型级防御闭环。

---

## 7. 结论

本文复现了 ACM MM 2024 的 PIP 方法，并评测了多攻击联合训练对其跨攻击检测的影响。PGD+CW 联合训练提高了 UAP 与 C&W 检测效果：UAP 上 AUROC 从 0.9433 升至 0.9805，TPR 从 0.6478 升至 0.8029，FPR 从 0.0257 降至 0.0113。该改进来自训练数据的调整，可在现有 PIP 流程中直接使用。

另一方面，detector-aware 自适应攻击可将 PIP Attention 的 AUROC 压低至约 0.32–0.36。因此，评测 PIP 类检测器时，需要同时报告 AUROC、低基础率 precision、ASR 与白盒 evasion。多攻击联合训练可以作为提升跨攻击检测效果的工程方案，其部署安全仍需结合具体 threat model 单独评估。

---

## 参考文献（课程项目口径）

1. Zhang et al. PIP: Detecting Adversarial Examples in Large Vision-Language Models via Attention Patterns of Irrelevant Probe Questions. ACM MM 2024.
2. Madry et al. Towards Deep Learning Models Resistant to Adversarial Attacks. ICLR 2018.
3. Carlini & Wagner. Towards Evaluating the Robustness of Neural Networks. IEEE S&P 2017.
4. Croce & Hein. Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks. ICML 2020.
5. Moosavi-Dezfooli et al. Universal Adversarial Perturbations. CVPR 2017.
6. Dai et al. InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning. NeurIPS 2023.
7. Li et al. BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models. ICML 2023.
8. Zhang et al. Improving Adversarial Transferability in MLLMs via Dynamic Vision-Language Alignment Attack. 2025.
9. QAVA: Query-Agnostic Visual Attack to Large Vision-Language Models. 2025.
10. IPGA: Enhancing Targeted Adversarial Attacks on LVLMs via Intermediate Projector. 2025.
11. The Security Threat of Compressed Projectors in Large Vision-Language Models. EMNLP Findings 2025.

---

## 附录：主要结果文件索引

- `pip/repro/REPRO_REPORT.md`：PIP 主复现结果；
- `pip/PRELIMINARY_RESULTS.md` §10.8：多攻击联合训练完整交叉网格；
- `RESEARCH_REPORT.md` §4.4：低基础率精确率；
- `RESEARCH_REPORT.md` §4.9：detector-aware 自适应攻击；
- `RESEARCH_REPORT.md` §4.10：Q-Former 因果 patching；
- `pipbench/results/causal_patching.csv`：Vicuna-7B 因果 patching 结果；
- `pipbench/results/qpatch_flan_t5_xl_100/qpatch_flan_log.json`：Flan-T5-XL 因果 patching 结果。
