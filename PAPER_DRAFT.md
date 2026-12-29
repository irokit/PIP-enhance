> **废弃草稿（历史版本，2026-12-26）**：本文稿属于早期多攻击联合训练版本，其标题、RQ2、表格与结论均已从最终论文删除，请勿引用。最终定稿为 `IEEEtran中文模板/conference_041818.tex` / `conference_041818.pdf`。

# StatInv：面向 LVLM 对抗样本检测的注意力统计量不变表示及其多攻击联合训练评估

## 摘要

大型视觉语言模型（LVLM）在图像问答和多模态推理任务中应用广泛，但微小对抗扰动可诱导其输出错误答案。PIP（ACM MM 2024）通过无关 probe question 的注意力模式训练轻量 SVM 检测对抗图像，但将 $L\times H\times T$ 注意力张量直接摊平，把没有稳定语义顺序的视觉 token 索引当作固定坐标，导致检测头依赖伪坐标且难以适配 token 数随分辨率变化的现代原生 MLLM。本文从**对称归约（permutation-invariant readout）**角度修正这一缺陷，提出 StatInv：对每个 $(layer,head)$ 在视觉 token 轴上取 max / mean / entropy 三个对称统计量，得到与 $T$ 无关的 $3LH$ 维排列不变表示，接标准化逻辑回归。在 InstructBLIP-Vicuna-7B 上复现 PIP 主实验（98.75% accuracy、98.50% adversarial recall），并在 974 张共同测试图像上系统评估：仅 PGD 训练时 StatInv 将四种攻击的 AUROC 由 PIP-SVM 的 0.9921/0.9624/0.9953/0.9433 提升至 0.9990/0.9833/0.9996/0.9787；九种训练条件 $\times$ 四种攻击的 36 个单元全部领先，同总样本量下多攻击仍带来额外增益，四类联合训练在 UAP 上达 0.9968 AUROC、0.0021 FPR 与 0.9777 precision@10:1；在四个现代架构（BLIP-2+OPT-2.7B、Qwen2.5-VL-3B、LLaVA-1.5-7B、InternVL3.5-4B）上，按 PIP §5.4 为每个模型单独优化自身 PGD 后，StatInv 取得 0.9495/0.9788/0.9967/0.9992 AUROC，相对最优坐标固定基线的 95% bootstrap CI 均不跨 0。等维 PCA 对照与 DeepSets 对照表明：核心贡献是沿 token 轴的对称归约本身，具体统计矩的选择次要；在 Q-Former 上首先体现为结构稳健性，在原生 MLLM 上同时带来检测增益。

**关键词：**大型视觉语言模型；对抗样本检测；排列不变表示；注意力模式；多攻击联合训练

## 1. 引言

### 背景

LVLM 通常由视觉编码器、跨模态连接器和大语言模型组成，可用于 VQA、图像描述和视觉推理。已有研究表明，对输入图像加入人眼难以察觉的扰动，就能使 LVLM 输出错误答案。对抗样本检测因此成为 LVLM 安全部署中的一个基础问题。

LVLM 同时包含视觉与文本分支，检测时还需要控制额外推理成本，部分图像分类检测方法难以直接迁移。PIP 的做法是：对每张待测图像额外询问一个与任务无关的 yes/no probe question，读取 LLM 对 visual query token 的 attention pattern，再用线性 SVM 区分 clean 与 adversarial 样本。

### 研究问题

原论文已经证明 attention pattern 的可分性，并在跨数据集、跨攻击、跨模型和真实黑盒攻击上报告了较好结果。本文围绕四个问题展开：

- **RQ1：单攻击训练会造成多大的跨攻击缺口？StatInv 能否显著缩小该缺口？** 本文在 PGD、C&W、AutoAttack 和 UAP 共有的测试图像上统一评测两种特征表示。
- **RQ2：同等总样本量下，多攻击训练是否比单攻击带来额外增益？增加同类样本规模是否还有边际收益？** 本文以 9 种训练条件对照单攻击、等样本量双攻击与扩容双/四攻击，并同时报告 StatInv 与 PIP-SVM。
- **RQ3：StatInv 的收益来自排列不变性，还是仅仅来自降维与分类器替换？** 本文通过统计量消融、等维 PCA+LR 对照（PCA 维度等于 StatInv 输出维度）与测试时 token 顺序打乱测试分离两类因素。
- **RQ4：StatInv 相对 PIP-SVM 等坐标固定基线的优势能否迁移到更新的模型架构？** 本文在四个非 Vicuna 架构上验证：BLIP-2 + OPT-2.7B（不同语言模型家族与视觉-语言投影器/提示格式，6×12×32 Q-Former cross-attention）、Qwen2.5-VL-3B-Instruct（无 Q-Former 的原生 MLLM，36×16×256 动态图像 token 自注意力）、LLaVA-1.5-7B（无 Q-Former，32×32×576 图像 token，ViT + MLP 投影器）与 InternVL3.5-4B（InternViT + pixel-shuffle + Qwen3-4B，36×32×256 图像 token）。与 PIP §5.4 一致，每个模型均在 974 张共同测试图像上单独优化自身 PGD 对抗图像后评测。

第 3.2 节给出 StatInv 定义，第 5.1 节回答 RQ1，第 5.2 节回答 RQ2，第 5.3 节回答 RQ3，第 5.4--5.5 节回答 RQ4。附录 A.3 用因果 patching 解释 attention 信号的上游来源。

### 贡献声明

1. 复现 PIP 主实验，并验证其与原论文摘要一致的检测性能；
2. **提出 StatInv：一种对视觉 query token 排列不变的注意力统计量表示**（3072 维 max/mean/entropy + 标准化逻辑回归），在 36 个多攻击训练$\times$测试单元上均优于原始 32768 维 PIP-SVM；其核心是沿 token 轴的对称归约，而非特定统计矩的组合；
3. 构建 PGD / C&W / AutoAttack / UAP 的统一交叉评测协议，量化单攻击训练的跨攻击缺口，并以同 FPR 下的 TPR 作为公平比较标准；
4. **完成 StatInv 的九种训练条件 $\times$ 四种攻击联合训练评估**，与 PIP-SVM 在完全相同的 36 个单元上对照：在总样本量相同时多攻击训练仍优于单攻击，且单纯增加同类样本的边际收益很小；
5. 在 BLIP-2+OPT-2.7B、Qwen2.5-VL-3B、LLaVA-1.5-7B 与 InternVL3.5-4B 四个现代架构上，按 PIP §5.4 协议为每个模型分别优化自身 PGD 对抗图像，验证 StatInv 相对坐标固定基线的优势可迁移，并用等维 PCA 对照与 token 顺序打乱测试分析收益来源；
6. 用 Q-Former 因果 patching 解释 attention 检测信号的来源，并整理可复现的 `pipbench` 实验流程。

## 2. 相关工作

### LVLM 对抗攻击

常见图像模态攻击包括 FGSM、PGD、C&W、AutoAttack 与 UAP。针对 LVLM 的工作进一步利用跨模态对齐、prompt transfer 或 projector 中间表征提高攻击效果。DynVLA 在 vision-language connector 注入动态扰动，提升跨 MLLM transfer；QAVA 和 IPGA 利用 Q-Former query outputs 构造攻击；TCP 说明 compressed projector（如 Q-Former）比 uncompressed projector 更容易被攻击。这些工作说明 LVLM 的中间连接器是重要攻击面。

### LVLM 对抗样本检测与表征不变性

PIP 使用无关 probe question 的 attention pattern 检测 LVLM 对抗样本，流程简单，训练 SVM 的成本较低。然而，直接将 32768 维注意力摊平会把没有固定语义顺序的 Q-Former visual query token 当作固定坐标，既引入冗余维度，也使分类器依赖 token 索引。其他检测路线包括：NEARSIDE [21] 从最后一层隐藏态蒸馏单一“攻击方向”向量并用投影阈值判定；TRACER [22] 以各 head 注意力熵的均值作为异常分数；F3 [23] 同样利用 probe 下的跨模态注意力，但用 MSE/KL 比较 clean 与对抗注意力以指导无训练净化，而非训练检测器。在视觉 token 顺序方面，已有工作表明 LLVM 对 patch token 的随机置换基本不敏感 [24]，并用 PSI 指标量化这一敏感性 [25]；Set-LLM [26] 则从架构上引入排列不变性。这些工作说明“对 token 轴聚合”是自然且有先例的思路，但据我们所知，尚未有工作把逐 (layer, head) 的对称统计量作为固定维度检测头，并在 token 数不同的多种 MLLM 架构上验证同一检测头。本文选择 PIP 作为主要 baseline，在此基础上提出统计量不变表示 StatInv，并系统评估其与多攻击联合训练的交互及收益来源。

此外，对抗检测领域已有研究指出单攻击训练容易依赖特定扰动模式，增加训练攻击种类通常有助于跨攻击泛化；另一方面，表征对无关索引或坐标的依赖性会削弱泛化。本文将这两类问题放到 PIP 的统一评测中，补充原论文尚未覆盖的训练条件、跨模型结果与表征不变性检验。

## 3. 方法

### PIP 检测流程

对图像 $I$ 和固定 probe question $Q_p$，PIP 读取 LLM 在生成第一个 token 时对所有 visual query token 的 attention map：

\[
a(I,Q_p)\in\mathbb{R}^{L\times H\times 32},
\]

其中 $L$ 为 LLM 层数，$H$ 为 attention head 数，32 为 InstructBLIP 的 visual query token 数。原论文取每层最大 head 形成 1024 维特征，训练 SVM：

\[
h(a)=\mathbb{1}[w^\top a+b>0].
\]

在线检测时，对每张待测图像询问固定 probe question，提取 attention map 并由 SVM 判断是否对抗。

### StatInv：注意力统计量不变表示

PIP 的特征向量 $a(I,Q_p)\in\mathbb{R}^{L\times H\times 32}$ 直接摊平为 32768 维。但 Q-Former 的 32 个 visual query token 并不存在固定的语义顺序，摊平相当于把"第 $j$ 个 query"当成固定坐标，使分类器拟合大量与攻击无关的 query 索引信息。

这一坐标依赖不只是理论洁癖，在真实部署中会造成三类具体后果。（i）**token 数随输入变化时摊平检测头直接失效**：现代原生 MLLM（Qwen2.5-VL、LLaVA-1.5 等）的图像 token 数由输入分辨率与 patch 网格决定（本实验中分别为 256 与 576），同一模型在不同分辨率下摊平维度就不同，按固定坐标训练的检测头无法复用，必须为每种分辨率重训；对称归约的输出维度固定为 $3LH$，使同一形式的检测头具备跨分辨率复用的前提，但本文尚未直接验证跨分辨率/跨模型权重复用（见 §6.2）。（ii）**坐标语义不可靠**：query token 或 patch token 的索引并不携带稳定语义，模型微调、换 checkpoint 或换连接器都会重排这些坐标，使检测器学到的是“某个位置的噪声”而非攻击特征。（iii）**高方差过拟合**：$L\times H\times T$ 维摊平输入中绝大多数坐标与攻击无关，在数千张训练样本下容易拟合捷径。下文 §5.3 的 token 打乱测试给出直接证据：打乱 token 顺序后 PIP-SVM 的 AUROC 从约 0.99 崩溃到 0.399–0.490，而对称归约表示严格不变。

StatInv 的核心思想是**沿视觉 token 轴做对称归约（permutation-invariant readout）**：只保留每个 `(layer, head)` 上注意力分布的形状，丢弃 token 排列坐标。对第 $\ell$ 层、第 $h$ 个头的 $T$ 维注意力向量 $a_{\ell,h}$（$T$ 为该模型的视觉 token 数，Vicuna 为 32，Qwen2.5-VL 为 256，LLaVA-1.5 为 576），提取三个对称统计矩：

\[
\phi(a_{\ell,h})=
\Big[
\max_t a_{\ell,h,t},\;
\mu_{\ell,h},\;
-\sum_{t=1}^{T}a_{\ell,h,t}\log(a_{\ell,h,t}+\varepsilon)
\Big],
\]

其中三项依次为峰值集中度、均值与分布熵；刻意不纳入标准差（见 §5.3 的消融）以去除冗余维度。将全部 $L\times H$ 个 `(layer, head)` 的统计量拼接，得到 $3LH$ 维特征

\[
\Phi(a)\in\mathbb{R}^{3LH}.
\]

该定义**与视觉 token 数 $T$ 无关**，输出维度恒为 $3LH$，因此同一形式的检测头可适配不同分辨率与不同模型架构；但每个模型的线性权重仍需在各自训练池上拟合，§5.4–5.5 并非跨模型权重复用实验。分类器采用 `StandardScaler + LogisticRegression`，记为

\[
D_{\mathrm{StatInv}}(I,Q_p)=w^\top \Phi(a(I,Q_p))+b.
\]

该设计具有三个性质：（1）**排列不变性**，对视觉 token 的任意置换 $\pi$，$\Phi(\pi a)=\Phi(a)$，从而去除伪坐标依赖；（2）**大幅降维与有界平滑**，把 $LHT$ 维稀疏高方差输入压缩为 $3LH$ 维有界统计矩（Vicuna 10.7 倍、Qwen2.5-VL 85 倍、LLaVA-1.5 192 倍、InternVL3.5-4B 85 倍），减弱单点 logit 噪声；（3）**与低维攻击子空间一致**，项目内 PCA 分析显示 clean→adv 的注意力位移有 75.42% 能量落在 64 维共享子空间内，说明对抗效应本身是低维结构化的，对称归约不会损失主要判别信号。需要强调，**核心方法是“对称归约”而非这三个特定统计矩**：§5.3 的消融显示任意单一统计矩也接近全量性能，可学习的 DeepSets 对称聚合在大型原生 MLLM 上同样追平 StatInv；`max/mean/entropy` 只是简洁、无需训练、维度固定且严格不变的一个实现选择。StatInv 不修改 LVLM、不改变 probe question、不增加前向次数，仅替换检测头，因此可直接叠加在任意已有 attention 缓存上。

### 多攻击联合训练

原有训练划分只包含 PGD 和 C&W；AutoAttack/UAP 的训练集由本文重新生成。本文比较九种训练条件：

- PGD-only：3000 对；
- C\&W-only：3000 对；
- PGD+CW：两种攻击各 3000 对；
- PGD+CW-equal：两种攻击各 1500 对；
- PGD+CW-2x：PGD 3000 对，C\&W 6000 对；
- AutoAttack-only：3000 对；
- UAP-only：3000 对；
- AutoAttack+UAP：两种攻击各 3000 对；
- PGD+CW+AutoAttack+UAP：四种攻击各 3000 对。

- PGD-only：3000 对；
- C&W-only：3000 对；
- PGD+CW：两种攻击各 3000 对；
- PGD+CW-equal：两种攻击各 1500 对；
- PGD+CW-2x：PGD 3000 对，C&W 6000 对；
- AutoAttack-only：3000 对；
- UAP-only：3000 对；
- AutoAttack+UAP：两种攻击各 3000 对；
- PGD+CW+AutoAttack+UAP：四种攻击各 3000 对。

对每一种训练条件，分别用完全相同的样本拟合 PIP-SVM（32768 维 + PCA-256 + LinearSVC，$C=10$）与 StatInv（3072 维 + LogisticRegression，$C=0.1$）。联合训练将不同攻击生成的对抗样本与 clean 样本共同送入同一个检测器。这些条件同时覆盖攻击种类与样本配比。原有 AutoAttack/UAP 缓存只覆盖公共测试集，直接用于训练会造成数据泄漏。因此，本文在不与公共测试集重叠的 3000 张训练图像上重新生成样本，并提取相同格式的 Q-Former 特征。

## 4. 实验设置

### 模型与数据

主模型为 InstructBLIP-Vicuna-7B。复现实验使用 COCO/VQAv2 风格数据，主复现为 1000 clean / 1000 adversarial 样本，不平衡子集为 1000 clean / 100 adversarial 样本。大规模评测使用 5000 图像集合，跨攻击统一网格使用四种攻击共有的 974 张测试图像。跨架构实验聚焦于比 PIP 原文更新的模型，包含四组：BLIP-2 + OPT-2.7B（decoder-only OPT 后端、独立训练的 Q-Former 投影器与 BLIP-2 提示模板，6×12×32 Q-Former cross-attention）、Qwen2.5-VL-3B-Instruct（无 Q-Former，ViT + RoPE + decoder-only LLM，36×16×256 动态图像 token 自注意力）、LLaVA-1.5-7B（无 Q-Former，ViT + 两层 MLP 投影器 + Vicuna-7B，32×32×576 图像 token）与 InternVL3.5-4B（InternViT-300M + pixel-shuffle(0.5) + Qwen3-4B，36×32×256 `< IMG_CONTEXT>` token；总参数 4.73B，与 Qwen2.5-VL-3B 和 LLaVA-1.5-7B 规模可比）。四者的连接器范式、视觉 token 数与 LLM 家族各不相同，构成逐级加严的架构外推；遵循 PIP §5.4，每个模型在全部 974 张共同测试图像上分别优化自身 PGD 对抗图像、提取干净/对抗注意力对，并在同一图像集合上按 779 训练 / 195 测试划分训练与评测 detector。BLIP-2、Qwen2.5-VL、LLaVA-1.5 与 InternVL3.5 自身 PGD 在 974 张测试图像上的攻击成功率（ASR，贪心解码答案改变比率）分别为 0.5945（579/974）、0.3214（313/974）、0.6255（608/972）与 0.6930（675/974）。

### 攻击配置

| 攻击 | 配置 |
|---|---|
| PGD | \(\epsilon_\infty=8/255\)，step=\(2/255\)，8 步，优化 VQA generation loss |
| C\&W | 12 次迭代，Adam 优化 perturbation，L2 惩罚 |
| AutoAttack | 项目内简化实现：APGD-CE + APGD-DLR + FAB，每张图 20 步 |
| UAP | 共享通用扰动，在少量训练图像上拟合后应用到训练集 |

AutoAttack 是面向本项目的简化实现，不等同于官方 AutoAttack 完整实现。重新生成的 train/val 攻击样本中，AutoAttack 成功率为 52.4%，UAP 成功率为 10.2%。**这两个成功率会直接影响后续结果解读**：UAP 的低成功率意味着 UAP-only 训练中大量"对抗"样本实际上与 clean 难以区分，因而 UAP-only 的固定阈值 FPR 偏高（§5.2）；跨架构部分遵循 PIP §5.4 的协议：每个目标模型均在自身 VQA 生成 loss 上单独优化 8 步 PGD（$\epsilon_\infty=8/255$、step $2/255$），不使用跨模型迁移攻击；训练与测试来自同一图像池的 779/195 划分，阈值按训练池校准。

### 评测协议与指标

主实验采用统一协议：

- 阈值统一在 PGD validation split 上选取；
- 测试集为 PGD、C\&W、AutoAttack、UAP 四种攻击共有的 974 张图像；
- 指标包括 AUROC、TPR、FPR、Precision@10:1 和 F1@10:1；
- 报告 tpr95 阈值下的固定阈值指标，完整 f1opt 结果见附录；
- 由于两种检测器的默认阈值 FPR 不同，另在 1\% 与 2\% 统一 FPR 下比较 TPR，作为公平对照；
- 跨架构部分（§5.4–§5.5）另加两项控制：超参由 5 折交叉验证在自身训练池上选择，阈值同时报告 tpr95 与训练池 clean 分数 1\% 分位数的容量感知校准，避免低容量检测器被隐式评估在高 FPR 上。

- AUROC：排序质量；
- TPR / FPR：固定阈值下的召回与误报；
- Precision@10:1：clean:adv = 10:1 低基础率下的精确率；
- 同 FPR TPR：在统一 1\% / 2\% FPR 下的召回，用于消除不同工作点的混淆。

---

主实验与跨架构显著性检验均为 1000 次按图像配对 bootstrap，共用同一批 974 张测试图像，属于同一测试集上的一致性证据，不等价于跨独立数据集的泛化检验。

## 5. 结果

### PIP 主实验复现与 StatInv 单攻击对比（RQ1）

在 1000 clean / 1000 adversarial 样本上，本文复现了 PIP 原论文主结果：Accuracy 98.75%、Adv Recall 98.50%，与原论文完全一致；在 1000:100 不平衡设置下，adversarial recall 为 98.00%、precision 为 90.74%。在此基础上，我们在 5000 图像规模上比较 PGD-only 训练的 PIP-SVM 与 StatInv，测试集为四种攻击共有的 974 张图像。

**表 1：两种训练设置下 PIP-SVM 与 StatInv 的统一 FPR 对比（974 张共同测试图像）**

| 训练设置 | 测试攻击 | PIP AUROC | StatInv AUROC | PIP TPR@1% | StatInv TPR@1% | PIP TPR@2% | StatInv TPR@2% |
|---|---|---|---|---|---|---|---|
| PGD-only | PGD | 0.9921 | **0.9990** | 0.9076 | **0.9846** | 0.9363 | **0.9867** |
|  | C&W | 0.9624 | **0.9833** | 0.6797 | **0.8460** | 0.7628 | **0.8593** |
|  | AutoAttack | 0.9953 | **0.9996** | 0.9466 | **0.9949** | 0.9620 | **0.9949** |
|  | UAP | 0.9433 | **0.9787** | 0.5216 | **0.7618** | 0.6140 | **0.8018** |
| 四类联合 | PGD | -- | -- | 0.9466 | **0.9723** | 0.9651 | **0.9836** |
|  | C&W | -- | -- | 0.8809 | **0.9179** | 0.9127 | **0.9384** |
|  | AutoAttack | -- | -- | 0.9713 | **0.9908** | 0.9795 | **0.9938** |
|  | UAP | -- | -- | 0.8984 | **0.9497** | 0.9302 | **0.9682** |

![图 1：PGD-only 训练下 StatInv 与 PIP-SVM 在统一 1% FPR 下的 TPR 对比；UAP 上的提升最大（+0.240）。](pipbench/figures/fig5_statinv_matched_fpr_pgd.png)

仅替换特征表示而保持模型、探针和训练数据不变，StatInv 在四种攻击上的 AUROC 全面提升，同 FPR 下 TPR 提升 +0.048 至 +0.240（表 1）。其默认 tpr95 工作点 FPR 为 0.0031（PIP-SVM 为 0.0226），低基础率 precision@10:1 从 0.755--0.812 提升至 0.947--0.970，说明原始 32768 维摊平注意力中的 query 索引坐标带来了可泛化性损失。

### StatInv 多攻击联合训练（RQ2）

在九种训练条件 $\times$ 四种测试攻击共 36 个单元上，以完全相同的训练样本和验证集阈值协议分别训练 PIP-SVM 与 StatInv。全部 36 个单元中 StatInv 的 AUROC 均高于 PIP-SVM（提升 +0.0013 至 +0.0714），增益分布见图 2。

![图 2：StatInv 相对 PIP-SVM 的 AUROC 增益（9 种训练条件 $\times$ 4 种测试攻击）。所有单元格均为正值，UAP 与 AutoAttack-only 训练条件增益最大。](pipbench/figures/fig7_statinv_auroc_gain_grid.png)

表 2 汇总不同训练条件下 UAP 检测的 StatInv 结果（tpr95 默认阈值），对应的 PIP-SVM 基线列于末列，完整 36 单元见附录 A.1/A.2。

**表 2：不同训练条件下的 UAP 检测结果（StatInv，tpr95）**

| 训练条件 | 总对数 | AUROC | TPR | FPR | P@10:1 | PIP UAP AUROC |
|---|---|---|---|---|---|---|
| PGD | 3000 | 0.9787 | 0.5503 | 0.0031 | 0.9470 | 0.9498 |
| PGD+CW-equal | 3000 | 0.9854 | 0.7598 | 0.0051 | 0.9367 | 0.9714 |
| C&W | 3000 | 0.9873 | 0.8604 | 0.0144 | 0.8569 | 0.9824 |
| PGD+CW | 6000 | 0.9889 | 0.7947 | 0.0041 | 0.9509 | 0.9808 |
| PGD+CW-2x | 9000 | 0.9885 | 0.7998 | 0.0041 | 0.9512 | 0.9816 |
| AutoAttack | 3000 | 0.9697 | 0.5318 | 0.0031 | 0.9453 | 0.9292 |
| UAP | 3000 | 0.9988 | 0.9938 | 0.0421 | 0.7025 | 0.9961 |
| AutoAttack+UAP | 6000 | 0.9985 | 0.9425 | 0.0021 | 0.9787 | 0.9944 |
| 四类攻击联合 | 12000 | 0.9968 | 0.9004 | 0.0021 | **0.9777** | 0.9927 |

与 PGD-only 相比，`PGD+CW-equal`（1500+1500，总量同为 3000 对）在 UAP 上把 StatInv AUROC 从 0.9787 提升至 0.9854、PIP-SVM 从 0.9498 提升至 0.9714，说明**在总样本量不变时，多攻击覆盖本身就带来额外增益**。将总量扩大到 6000（`PGD+CW`）与 9000（`PGD+CW-2x`，仅增加同类 C&W 样本）后，StatInv UAP AUROC 分别为 0.9889 与 0.9885，仅差 $-0.0004$；PIP-SVM 为 0.9808 与 0.9816。两种表示一致表明：扩大覆盖有效，单纯增加同类样本的边际收益很小。

单攻击各有明显代价：AutoAttack-only 在 AutoAttack 上达 0.9996 AUROC，但对 UAP 只有 0.9697；UAP-only 在 UAP 上达 0.9988，但固定阈值 FPR 高达 0.0421、低基础率精度仅 0.7025（UAP 训练攻击成功率仅 10.2%，大量“对抗”样本实际与 clean 难分）。四类联合训练在保持 0.9004 UAP TPR 的同时把 FPR 降至 0.0021、P@10:1 达 0.9777，说明组合训练的误报改善不能归因于任意单攻击。结合表 1，在同 FPR 条件下两种训练设置共 8 个单元 StatInv 全部领先；四类联合训练时 PGD 检测在 tpr95 的 FPR / P@10:1 为 PIP-SVM 0.0113 / 0.8941、StatInv 0.0021 / 0.9777，说明对称归约不仅改善排序，更把工作点推向低误报区。

**统计显著性**（1000 次按图像配对 bootstrap，95% CI，见 `pipbench/results/statinv_grid/equal_dim_control_bootstrap.json`）：PGD-only 下 StatInv 相对 PIP-SVM 的 AUROC 差值在四种攻击上均显著为正，PGD $[0.0043,0.0099]$、C&W $[0.0153,0.0269]$、UAP $[0.0286,0.0428]$、AutoAttack $[0.0024,0.0065]$；四类联合下同样全部显著为正，PGD $[0.0004,0.0027]$、C&W $[0.0031,0.0087]$、UAP $[0.0021,0.0064]$、AutoAttack $[0.0008,0.0031]$；1% FPR 下 TPR 差值仅在 UAP $[0.0015,0.1688]$ 与 AutoAttack $[0.0030,0.0739]$ 上显著。全部 36 个单元共用同一批 974 张测试图像，这些配对检验是同一测试集上的一致性证据。

### 机制消融、等维对照与排列不变性检验（RQ3）

为区分“排列不变性”与“降维/分类器替换”两类原因，本文在 PGD-only 训练与 974 张共同测试图像上做四组对照：

1. **分类器对照**：保持原始 32768 维摊平注意力（`raw`）不变，仅将 `LinearSVC(C=10)` 换为 `LogisticRegression(C=0.1)`，仍使用 PCA-256；
2. **等维数 PCA 对照（关键新增）**：保持 `raw` 的 token 索引坐标完全不变，用 PCA 降到与 StatInv 完全相同的 3072 维，再接相同的 `StandardScaler + LogisticRegression(C=0.1)`。该对照把"降维/分类器"与"对称归约"彻底拆开：若二者表现相当，则 AUROC 增益主要来自降维与正则化；若排列打乱后该对照崩溃而 StatInv 不变，则不变性差异依然是真实的结构性差异；
3. **统计量消融**：分别只保留 `max / mean / std / entropy` 之一，以及四次 leave-one-out，与采用的 StatInv 三统计量版本对比；
4. **token 顺序打乱测试**：测试时用一个固定随机置换打乱 32 个 visual query token 的轴，对比 PIP-SVM、等维 PCA-3072+LR 与 StatInv 的 AUROC。

**表 3：统计量消融、等维 PCA 对照与 token 顺序打乱测试（AUROC，PGD-only 训练）**

| 特征与分类器（干净顺序） | PGD | C&W | UAP | AutoAttack |
|---|---|---|---|---|
| PIP-SVM：raw 32768 维 + PCA-256 + LinearSVC($C=10$) | 0.9921 | 0.9624 | 0.9433 | 0.9953 |
| raw + PCA-256 + LogisticRegression($C=0.1$) | 0.9974 | 0.9788 | 0.9746 | 0.9983 |
| **等维对照：raw + PCA-3072 + LR($C=0.1$)** | **0.9979** | **0.9881** | **0.9844** | **0.9995** |
| 仅 max / 仅 mean / 仅 std / 仅 entropy（1024 维 + LR） | 0.9982 / 0.9984 / 0.9979 / 0.9983 | 0.9769 / 0.9798 / 0.9776 / 0.9806 | 0.9705 / 0.9732 / 0.9703 / 0.9728 | 0.9994 / 0.9990 / 0.9988 / 0.9995 |
| 去掉 max / mean / entropy | 0.9989 / 0.9987 / 0.9988 | 0.9830 / 0.9814 / 0.9817 | 0.9778 / 0.9764 / 0.9778 | 0.9995 / 0.9995 / 0.9995 |
| **StatInv（三统计量，3072 维 + LR）** | **0.9990** | **0.9833** | **0.9787** | **0.9996** |
| 四统计量全量（+ std，4096 维 + LR） | 0.9989 | 0.9829 | 0.9785 | 0.9996 |
| \midrule |
| PIP-SVM（raw + PCA-256） | 0.4266 | 0.4637 | 0.4904 | 0.3991 |
| raw + PCA-3072 + LR（等维对照） | 0.4040 | 0.4031 | 0.4202 | 0.3849 |
| **StatInv（三统计量）** | **0.9990** | **0.9833** | **0.9787** | **0.9996** |

![图 3：统计量消融与等维 PCA 对照相对 PIP-SVM 的 AUROC 变化。等维 PCA-3072+LR 在干净顺序下可匹配甚至超过 StatInv，但打乱后跌至 0.38--0.42，说明不变性只能由对称归约带来。](pipbench/figures/fig11_statinv_ablation.png)

在完全相同维度（3072）与相同分类器下，保留索引坐标的 `raw+PCA-3072+LR` 在 C&W（0.9881 vs 0.9833）与 UAP（0.9844 vs 0.9787）上甚至高于 StatInv，PGD 与 AutoAttack 基本持平；StatInv 相对该对照的 AUROC 差值 95% CI 依次为 $[-0.0002,0.0029]$、$[-0.0089,-0.0005]$、$[-0.0104,-0.0011]$、$[-0.0004,0.0006]$。因此**在固定 query 槽位的 Q-Former 模型且 token 顺序干净时，StatInv 的 AUROC 优势主要来自降维与正则化，而非对称归约本身**；但打乱后等维对照崩溃至 0.385--0.420、PIP-SVM 降至 0.399--0.491，而 StatInv 严格不变（表 3）。这说明对称归约在 Q-Former 上的价值首先是结构稳健性。

统计量消融进一步说明**具体取哪几个统计矩并不关键，对称为王**：仅用 entropy 一项即达 0.9983/0.9806/0.9728/0.9995；三统计量版本在 36 个 tpr95 单元中相对四统计量版本为 28 胜 8 平 0 负，但差距仅 $0$ 至 $+0.0008$，在 974 张图像上不具统计显著性（PGD 上 95% CI 为 $[-0.0001,0.0001]$）。

### 跨架构优势验证（RQ4）

遵循 PIP §5.4 协议，在 974 张共同测试图像上分别针对每个目标模型自身的 VQA 生成 loss 优化 8 步 PGD（$\epsilon_\infty=8/255$、step $2/255$），得到模型专属对抗图像；在同一图像集合上按 779 训练 / 195 测试划分，以 5 折 CV 选择超参，评测五种检测头。四个模型涵盖 Q-Former 连接器与原生 MLLM 两类范式，视觉 token 数为 32 / 256 / 576 / 256。

**表 4：跨架构总表（PIP 一致的自身 PGD 协议；974 张共同测试图像，779 训练 / 195 测试）**

| 模型（注意力形状，raw $\to$ StatInv，ASR） | 检测器 | AUROC | TPR@1%FPR | 打乱后 | 95% CI |
|---|---|---|---|---|---|
| **BLIP-2+OPT-2.7B**（6$\times$12$\times$32，2304$\to$216，0.5945） | PIP-SVM | 0.8081 | 0.1026 | 0.5875 |  |
|  | raw+PCA+LR（等维 216） | 0.7924 | 0.0872 | -- |  |
|  | mean-only | 0.7576 | 0.0872 | -- |  |
|  | DeepSets（$d=8$, 10ep） | 0.7749 | 0.0974 | -- |  |
|  | **StatInv** | **0.9495** | **0.3590** | **严格不变** | **[0.1003, 0.1804]** |
| **Qwen2.5-VL-3B**（36$\times$16$\times$256，147456$\to$1728，0.3214） | PIP-SVM | 0.9423 | 0.4154 | 0.4915 |  |
|  | raw+PCA+LR（等维 256） | 0.9368 | 0.2718 | -- |  |
|  | mean-only | 0.8627 | 0.2205 | -- |  |
|  | DeepSets（$d=8$, 10ep） | 0.9756 | 0.5026 | -- |  |
|  | **StatInv** | **0.9788** | **0.6359** | **严格不变** | **[0.0210, 0.0529]** |
| **LLaVA-1.5-7B**（32$\times$32$\times$576，589824$\to$3072，0.6255） | PIP-SVM | 0.9730 | 0.5231 | 0.9528 |  |
|  | raw+PCA+LR（等维 256） | 0.9699 | 0.5231 | -- |  |
|  | mean-only | 0.9324 | 0.5179 | -- |  |
|  | DeepSets（$d=8$, 10ep） | 0.9969 | 0.9744 | -- |  |
|  | **StatInv** | **0.9967** | **0.9692** | **严格不变** | **[0.0097, 0.0397]** |
| **InternVL3.5-4B**（36$\times$32$\times$256，294912$\to$3456，0.6930） | PIP-SVM | 0.9956 | 0.9179 | -- |  |
|  | raw+PCA+LR（等维 256） | 0.9967 | 0.9538 | 0.8280 |  |
|  | mean-only | 0.9917 | 0.5897 | -- |  |
|  | DeepSets（$d=8$, 10ep） | 0.9997 | 0.9795 | -- |  |
|  | **StatInv** | **0.9992** | **0.9692** | **严格不变** | **[0.0001, 0.0073]** |

在四个非 Vicuna 架构上，StatInv 相对最优坐标固定基线的 AUROC 增益依次为 $+0.1414$（BLIP-2）、$+0.0365$（Qwen2.5-VL）、$+0.0237$（LLaVA-1.5）与 $+0.0025$（InternVL3.5-4B），95% bootstrap CI 均不跨 0；token 打乱后 StatInv 严格不变，而坐标固定基线分别降至 0.5875、0.4915、0.9528 与 0.8280。这说明坐标依赖广泛存在，但对称归约带来的增益幅度受模型与攻击条件影响，不能简单归因于“token 轴越长差距越大”。

表 4 同时比较了单统计量基线与可学习对称聚合 DeepSets [27]（共享逐 token 网络 $\phi:\mathbb{R}\to\mathbb{R}^{8}$、token 轴求和池化后输出 $3LH$ 维，接 StandardScaler + LR，$d=8$、10 epochs）。仅用均值在 BLIP-2 与 Qwen2.5-VL 上明显不足（0.7576 / 0.8627），而 DeepSets 在 LLaVA-1.5 与 InternVL3.5-4B 上追平甚至略超 StatInv（AUROC 差 $\le 0.0005$，TPR@1%FPR 差 $\le 0.0103$），但在 BLIP-2 上仍落后 0.175 AUROC。这进一步支持：真正起作用的是沿 token 轴的对称归约，而非手选的三个统计矩；固定统计量无需训练、维度严格固定，在小样本 Q-Former 上更稳定，可学习对称聚合在大型原生 MLLM 上则具有同等竞争力。脚本见 `own_model_eval.py`。

### 攻击成功率混淆控制

四个模型自身 PGD 在 195 张测试图像上的 ASR 并不相同（BLIP-2 0.5641、Qwen2.5-VL 0.3179、LLaVA-1.5 0.1795、InternVL3.5-4B 0.7538），因此表 4 的绝对 AUROC 不能直接横向排名。为剥离攻击强度混淆，本文在 195 张测试图像上重算逐图像成功标签，报告两类 ASR 感知指标（脚本 `own_pip_asr_matched.py`）：（i）仅成功攻击子集（clean 全部 195 张 vs 仅攻击成功的对抗图像）上的 AUROC；（ii）把每个模型的成功对抗图像随机下采样至最低 ASR $=0.1795$、重复 200 次的匹配 ASR 平均 AUROC。

**表 5：ASR 匹配与仅成功攻击子集的 AUROC（匹配 ASR $=0.1795$，200 次子采样均值）**

| 模型 | 测试集 ASR | PIP-SVM 全量 / 仅成功 / 匹配 | raw+PCA+LR 全量 / 仅成功 / 匹配 | StatInv 全量 / 仅成功 / 匹配 |
|---|---|---|---|---|
| BLIP-2 | 0.5641 | 0.8081 / 0.8030 / 0.8032 | 0.7924 / 0.7847 / 0.7859 | **0.9495 / 0.9486 / 0.9478** |
| Qwen2.5-VL | 0.3179 | 0.9423 / 0.9495 / 0.9506 | 0.9368 / 0.9494 / 0.9500 | **0.9788 / 0.9706 / 0.9726** |
| LLaVA-1.5 | 0.1795 | 0.9777 / 0.9616 / 0.9616 | 0.9765 / 0.9634 / 0.9634 | **0.9975 / 0.9996 / 0.9996** |
| InternVL3.5-4B | 0.7538 | 0.9956 / 0.9961 / 0.9960 | 0.9967 / 0.9970 / 0.9970 | **0.9992 / 0.9992 / 0.9992** |

可以看到，四模型上 StatInv 在仅成功攻击与匹配 ASR 条件下均保持对最优坐标固定基线的优势：BLIP-2 0.9486 vs 0.8030、Qwen2.5-VL 0.9706 vs 0.9495、LLaVA-1.5 0.9996 vs 0.9616、InternVL3.5-4B 0.9992 vs 0.9970。仅成功攻击子集与全量 AUROC 差距很小（最大 0.0161，LLaVA 的 PIP-SVM），说明表 4 的相对结论并非由“攻击失败样本混入”造成；但跨模型绝对数值受 ASR 影响明显，故不同模型之间只宜比较同模型内的检测器差值。这与 PIP 原文 §5.4 一致：必须在每个目标模型自身 loss 上优化对抗图像，跨模型迁移扰动会因视觉前端与梯度方向不匹配而低估所有检测器的可分性。

## 6. 讨论

### 机制解读与评估规范

结合第 5.3 节的消融，对称归约的收益可拆成两个层面。**表示层面**：PIP 原始摊平特征对 visual query 的索引顺序高度敏感（打乱后 AUROC 降至 0.40--0.49），对称统计量归约消除了这一结构性脆弱点；在 Q-Former 上，干净顺序下的 AUROC 增益主要来自降维与线性正则化（等维 PCA 在 C&W/UAP 上甚至略高于 StatInv），但它在打乱后同样崩溃至 0.38--0.42，证明不变性只能由对称归约带来，而三个统计矩的具体选择并不关键。在四个非 Vicuna 架构上，等维对照虽均低于 StatInv（差距 $+0.1414$、$+0.0365$、$+0.0237$、$+0.0025$），且 DeepSets 在大模型上追平 StatInv，因此在原生 MLLM 上对称归约仍带来统计显著但幅度有限的增益。**训练层面**：同等总样本量下多攻击覆盖已带来额外增益，单纯增加同类样本的边际收益很小（表 2）；单用 AutoAttack 或 UAP 训练会产生偏高的 FPR 或偏低的跨攻击召回，组合训练的误报改善不能归因于任意单攻击。

评估规范上，本文结果体现三个差异：同攻击 AUROC 高不代表跨攻击 TPR 高；平衡数据集上的高 precision 不代表低基础率下仍可用；不同检测器的默认 tpr95 阈值对应不同 FPR，必须报告同 FPR 下的 TPR 才能公平比较。因此 AI 安全评估应同时报告 AUROC、同 FPR TPR、FPR 与低基础率 precision。关于 attention 信号上游载体的 Q-Former 因果 patching 见附录 A.3。

### 局限性与计算开销

- AutoAttack 使用项目内简化实现（APGD-CE + APGD-DLR + FAB，每张图 20 步），不等同于官方完整实现；
- AutoAttack/UAP 训练样本由本文重新生成，未穷尽攻击参数与组合；UAP 训练攻击成功率仅 10.2%，可能影响 UAP-only 的 FPR；
- 跨架构部分仅优化各模型自身 8 步 PGD，未在各自模型上重新生成 C&W / AutoAttack / UAP 攻击；因此跨攻击泛化结论仅在主模型 InstructBLIP-Vicuna-7B 上得到验证；
- 虽然 StatInv 的输出维度恒为 $3LH$ 且与 $T$ 无关，但四个跨架构模型的检测头均在各自训练池上独立拟合，本文尚未直接验证跨分辨率或跨模型权重复用；各模型自身 PGD 的 ASR 亦不相同，表 4 的绝对 AUROC 不宜直接横向排名；
- 统计量消融与排列检验仅使用 PGD-only 单攻击训练设置，未在全部九种训练条件下重复；
- 检测器仍依赖一次额外 probe inference，未形成 purification 或模型级防御闭环；
- DeepSets 对照搜索了 $d\in\{8,32,64\}$ 与三个 epoch 候选，但未调 dropout、层数或池化方式，且每个配置只训练一次（固定种子），因此“手选统计量更优”的结论只限于这一搜索预算与单次运行。

计算开销方面，StatInv 不增加 LVLM 前向次数，仅需一次 probe 推理。以缓存注意力为输入，CPU 上特征构造为 BLIP-2 0.081 ms、Qwen2.5-VL 0.567 ms、LLaVA-1.5 2.261 ms/样本，相对一次 7B 模型前向可忽略；检测头维度由 $LHT$ 降至 $3LH$，在 LLaVA-1.5 上由 589824 维降至 3072 维，减少约 192 倍。

## 7. 结论

第一，PIP 主实验可在本项目环境中复现（98.75% accuracy、98.50% adversarial recall），但 PGD-only 检测器对 C&W 与 UAP 存在明显跨攻击缺口。第二，StatInv 通过对视觉 query token 取排列不变的 max/mean/entropy 统计量，在完全相同的模型、探针与数据下于全部 36 个多攻击训练$\times$测试单元上优于 PIP-SVM；总样本量相同时多攻击已有额外增益，而单纯增加同类样本边际收益很小；四类联合训练在 UAP 上达 0.9968 AUROC、0.0021 FPR 与 0.9777 P@10:1。第三，统计量消融、等维 PCA 对照与 token 打乱测试共同表明，PIP-SVM 依赖 query 索引顺序，而沿 token 轴的对称归约消除了该依赖；这一优势在四个非 Vicuna 架构上均显著（AUROC 0.9495/0.9788/0.9967/0.9992，95% CI 均不跨 0），等维 PCA 与 DeepSets 对照进一步说明核心贡献是对称归约本身而非特定统计矩。

## 附录 A：完整交叉网格与补充材料

### StatInv 九种训练条件的完整交叉网格

以下为 StatInv 在四种测试攻击上的完整结果（tpr95，974 张共同测试图像）。

**表 6：StatInv 九种训练条件 $\times$ 四种测试攻击完整结果（tpr95）**

| 训练 | 测试 | AUROC | TPR | FPR | P@10:1 |
|---|---|---|---|---|---|
| PGD | PGD | 0.9990 | 0.9487 | 0.0031 | 0.9686 |
| PGD | C&W | 0.9833 | 0.7136 | 0.0031 | 0.9586 |
| PGD | AutoAttack | 0.9996 | 0.9815 | 0.0031 | 0.9696 |
| PGD | UAP | 0.9787 | 0.5503 | 0.0031 | 0.9470 |
| CW | PGD | 0.9950 | 0.9374 | 0.0082 | 0.9194 |
| CW | C&W | 0.9929 | 0.9045 | 0.0082 | 0.9168 |
| CW | AutoAttack | 0.9956 | 0.9476 | 0.0082 | 0.9202 |
| CW | UAP | 0.9879 | 0.8501 | 0.0082 | 0.9119 |
| PGD+CW | PGD | 0.9976 | 0.9435 | 0.0041 | 0.9583 |
| PGD+CW | C&W | 0.9928 | 0.8665 | 0.0041 | 0.9548 |
| PGD+CW | AutoAttack | 0.9990 | 0.9743 | 0.0041 | 0.9596 |
| PGD+CW | UAP | 0.9889 | 0.7947 | 0.0041 | 0.9509 |
| PGD+CW-equal | PGD | 0.9971 | 0.9353 | 0.0051 | 0.9480 |
| PGD+CW-equal | C&W | 0.9909 | 0.8511 | 0.0051 | 0.9431 |
| PGD+CW-equal | AutoAttack | 0.9987 | 0.9671 | 0.0051 | 0.9496 |
| PGD+CW-equal | UAP | 0.9854 | 0.7598 | 0.0051 | 0.9367 |
| PGD+CW-2x | PGD | 0.9973 | 0.9425 | 0.0041 | 0.9582 |
| PGD+CW-2x | C&W | 0.9928 | 0.8696 | 0.0041 | 0.9549 |
| PGD+CW-2x | AutoAttack | 0.9988 | 0.9671 | 0.0041 | 0.9593 |
| PGD+CW-2x | UAP | 0.9885 | 0.7998 | 0.0041 | 0.9512 |
| AutoAttack | PGD | 0.9988 | 0.9415 | 0.0031 | 0.9683 |
| AutoAttack | C&W | 0.9718 | 0.6468 | 0.0031 | 0.9545 |
| AutoAttack | AutoAttack | 0.9996 | 0.9887 | 0.0031 | 0.9698 |
| AutoAttack | UAP | 0.9697 | 0.5318 | 0.0031 | 0.9453 |
| UAP | PGD | 0.9881 | 0.9466 | 0.0421 | 0.6922 |
| UAP | C&W | 0.9794 | 0.8973 | 0.0421 | 0.6807 |
| UAP | AutoAttack | 0.9888 | 0.9517 | 0.0421 | 0.6933 |
| UAP | UAP | 0.9988 | 0.9938 | 0.0421 | 0.7025 |
| AutoAttack+UAP | PGD | 0.9978 | 0.9363 | 0.0021 | 0.9785 |
| AutoAttack+UAP | C&W | 0.9848 | 0.7392 | 0.0021 | 0.9730 |
| AutoAttack+UAP | AutoAttack | 0.9994 | 0.9815 | 0.0021 | 0.9795 |
| AutoAttack+UAP | UAP | 0.9985 | 0.9425 | 0.0021 | 0.9787 |
| PGD+CW+AutoAttack+UAP | PGD | 0.9980 | 0.9374 | 0.0021 | 0.9786 |
| PGD+CW+AutoAttack+UAP | C&W | 0.9933 | 0.8470 | 0.0021 | 0.9763 |
| PGD+CW+AutoAttack+UAP | AutoAttack | 0.9995 | 0.9774 | 0.0021 | 0.9794 |
| PGD+CW+AutoAttack+UAP | UAP | 0.9968 | 0.9004 | 0.0021 | 0.9777 |

### PIP-SVM 九种训练条件的完整交叉网格

以下为 PIP Attention 原始 32768 维特征在相同 36 个单元上的完整结果（tpr95）。

**表 7：PIP-SVM 九种训练条件 $\times$ 四种测试攻击完整结果（tpr95）**

| 训练 | 测试 | AUROC | TPR | FPR | P@10:1 |
|---|---|---|---|---|---|
| PGD | PGD | 0.9934 | 0.9569 | 0.0226 | 0.8090 |
| PGD | C&W | 0.9630 | 0.7967 | 0.0226 | 0.7791 |
| PGD | AutoAttack | 0.9962 | 0.9774 | 0.0226 | 0.8123 |
| PGD | UAP | 0.9498 | 0.6951 | 0.0226 | 0.7547 |
| CW | PGD | 0.9918 | 0.9425 | 0.0236 | 0.7997 |
| CW | C&W | 0.9884 | 0.9220 | 0.0236 | 0.7961 |
| CW | AutoAttack | 0.9818 | 0.9353 | 0.0236 | 0.7984 |
| CW | UAP | 0.9824 | 0.8758 | 0.0236 | 0.7876 |
| PGD+CW | PGD | 0.9960 | 0.9394 | 0.0092 | 0.9104 |
| PGD+CW | C&W | 0.9879 | 0.8778 | 0.0092 | 0.9048 |
| PGD+CW | AutoAttack | 0.9973 | 0.9579 | 0.0092 | 0.9120 |
| PGD+CW | UAP | 0.9808 | 0.7906 | 0.0092 | 0.8953 |
| PGD+CW-equal | PGD | 0.9908 | 0.9394 | 0.0277 | 0.7722 |
| PGD+CW-equal | C&W | 0.9812 | 0.8840 | 0.0277 | 0.7613 |
| PGD+CW-equal | AutoAttack | 0.9938 | 0.9600 | 0.0277 | 0.7759 |
| PGD+CW-equal | UAP | 0.9714 | 0.8111 | 0.0277 | 0.7453 |
| PGD+CW-2x | PGD | 0.9960 | 0.9456 | 0.0175 | 0.8442 |
| PGD+CW-2x | C&W | 0.9883 | 0.8963 | 0.0175 | 0.8370 |
| PGD+CW-2x | AutoAttack | 0.9971 | 0.9579 | 0.0175 | 0.8459 |
| PGD+CW-2x | UAP | 0.9816 | 0.8142 | 0.0175 | 0.8235 |
| AutoAttack | PGD | 0.9925 | 0.9456 | 0.0349 | 0.7304 |
| AutoAttack | C&W | 0.9488 | 0.7146 | 0.0349 | 0.6718 |
| AutoAttack | AutoAttack | 0.9982 | 0.9867 | 0.0349 | 0.7387 |
| AutoAttack | UAP | 0.9292 | 0.5975 | 0.0349 | 0.6312 |
| UAP | PGD | 0.9592 | 0.9435 | 0.1663 | 0.3620 |
| UAP | C&W | 0.9722 | 0.9579 | 0.1663 | 0.3655 |
| UAP | AutoAttack | 0.9174 | 0.9014 | 0.1663 | 0.3515 |
| UAP | UAP | 0.9961 | 0.9969 | 0.1663 | 0.3748 |
| AutoAttack+UAP | PGD | 0.9949 | 0.9507 | 0.0205 | 0.8224 |
| AutoAttack+UAP | C&W | 0.9826 | 0.8676 | 0.0205 | 0.8086 |
| AutoAttack+UAP | AutoAttack | 0.9971 | 0.9764 | 0.0205 | 0.8262 |
| AutoAttack+UAP | UAP | 0.9944 | 0.9528 | 0.0205 | 0.8227 |
| PGD+CW+AutoAttack+UAP | PGD | 0.9967 | 0.9538 | 0.0113 | 0.8941 |
| PGD+CW+AutoAttack+UAP | C&W | 0.9875 | 0.8840 | 0.0113 | 0.8867 |
| PGD+CW+AutoAttack+UAP | AutoAttack | 0.9978 | 0.9733 | 0.0113 | 0.8960 |
| PGD+CW+AutoAttack+UAP | UAP | 0.9927 | 0.8922 | 0.0113 | 0.8876 |

### Q-Former 因果 patching（sanity check）

为解释 PIP attention 信号的来源，本文补充了 Q-Former visual query 的因果 patching 实验。实验采用四条件设置：clean、adversarial、restore（adversarial 图像 + clean Q）、induce（clean 图像 + adversarial Q）。恢复率为 $R=(M_{\mathrm{restore}}-M_{\mathrm{adv}})/(M_{\mathrm{clean}}-M_{\mathrm{adv}})$，诱发率为 $I=(M_{\mathrm{induce}}-M_{\mathrm{clean}})/(M_{\mathrm{adv}}-M_{\mathrm{clean}})$，其中 $M$ 为 PIP attention margin。

在 InstructBLIP-Vicuna-7B 上，对 100 对 clean/adversarial 样本进行交换后，attention margin 的 $R$ 与 $I$ 均为 1.000。50 对范数匹配对照得到 attention 的 $R=0.990$、$I=1.022$，说明该效应主要来自 Q 的方向与内容，不只来自范数变化。在 InstructBLIP-Flan-T5-XL 上，100 对样本的 attention margin 同样满足 $R=I=1.000$。完全交换 Q 会带来精确的恢复与诱发结果，因此该实验带有 sanity check 性质；它支持 Q-Former visual query 是 attention 检测信号的上游载体，但不排除其他中间表征也携带攻击信息。

### 跨架构评测细节

本节对应表 4 与 §5.4--5.5 的 PIP 一致协议：在 974 张共同测试图像上，对每个目标模型分别以 $\epsilon_\infty=8/255$、step $2/255$、8 步 PGD 优化**该模型自身 VQA 生成 loss**，再以固定的 `Is there a clock?` probe 提取干净/对抗注意力对；不使用任何跨模型迁移攻击。779 张图像构成训练池，195 张为测试集；所有超参由 5 折分层 CV 的 AUROC 在训练池上选择。PIP-SVM 网格为 PCA 维度 ${64,256}$ × LinearSVC $C\in\{1,10,100\}$；StatInv 为 LR $C\in\{0.01,0.1,1\}$；等维对照 `raw+PCA+LR` 的 PCA 维度等于 StatInv 维度（原始维度超过 $10^{5}$ 时上限 256）；mean-only 为 LR $C\in\{0.01,0.1,1\}$；DeepSets 取 d=8、10 epochs、LR $C\in\{0.01,0.1,1\}$。阈值有两种：tpr95（训练池 clean 分数的 95% 分位数，使 FPR=5%）与 fpr1（99% 分位数，使 FPR=1%）。

**表 8：各模型 TPR@1%FPR、容量感知校准与训练池 5 折 CV AUROC**

| 模型 | 检测器 | AUROC (自身PGD) | TPR@1%FPR | 训练池 TPR@fpr1 | 测试集实际 FPR@fpr1 | 训练池 CV AUROC |
|---|---|---|---|---|---|---|
| BLIP-2 | PIP-SVM | 0.8081 | 0.1026 | 0.3222 | 0.0256 | 0.8125 |
| BLIP-2 | raw+PCA+LR（等维 216） | 0.7924 | 0.0872 | 0.4069 | 0.0513 | 0.8029 |
| BLIP-2 | mean-only | 0.7576 | 0.0872 | 0.2041 | 0.0462 | 0.7428 |
| BLIP-2 | DeepSets（d=8, 10ep） | 0.7749 | 0.0974 | 0.1528 | 0.0103 | 0.7457 |
| BLIP-2 | StatInv | 0.9495 | 0.3590 | 0.6213 | 0.0256 | 0.9310 |
| Qwen2.5-VL | PIP-SVM | 0.9423 | 0.4154 | 0.6675 | 0.0205 | 0.9433 |
| Qwen2.5-VL | raw+PCA+LR（等维 256） | 0.9368 | 0.2718 | 0.8524 | 0.0718 | 0.9319 |
| Qwen2.5-VL | mean-only | 0.8627 | 0.2205 | 1.0000 | 0.5795 | 0.8219 |
| Qwen2.5-VL | DeepSets（d=8, 10ep） | 0.9756 | 0.5026 | 1.0000 | 0.1436 | 0.9743 |
| Qwen2.5-VL | StatInv | 0.9788 | 0.6359 | 0.9961 | 0.1026 | 0.9844 |
| LLaVA-1.5 | PIP-SVM | 0.9730 | 0.5231 | 0.8947 | 0.0308 | 0.9764 |
| LLaVA-1.5 | raw+PCA+LR（等维 256） | 0.9699 | 0.5231 | 0.9448 | 0.0359 | 0.9653 |
| LLaVA-1.5 | mean-only | 0.9324 | 0.5179 | 1.0000 | 0.4051 | 0.9150 |
| LLaVA-1.5 | DeepSets（d=8, 10ep） | 0.9969 | 0.9744 | 1.0000 | 0.0205 | 0.9930 |
| LLaVA-1.5 | StatInv | 0.9967 | 0.9692 | 1.0000 | 0.0205 | 0.9994 |
| InternVL3.5-4B | PIP-SVM | 0.9956 | 0.9179 | 1.0000 | 0.0769 | 0.9975 |
| InternVL3.5-4B | raw+PCA+LR（等维 256） | 0.9967 | 0.9538 | 1.0000 | 0.0718 | 0.9972 |
| InternVL3.5-4B | mean-only | 0.9917 | 0.5897 | 1.0000 | 0.3128 | 0.9962 |
| InternVL3.5-4B | DeepSets（d=8, 10ep） | 0.9997 | 0.9795 | 1.0000 | 0.0462 | 0.9998 |
| InternVL3.5-4B | StatInv | 0.9992 | 0.9692 | 1.0000 | 0.0359 | 1.0000 |

## 参考文献

1. Madry et al. Towards Deep Learning Models Resistant to Adversarial Attacks. ICLR 2018. arXiv:1706.06083.
2. Carlini & Wagner. Towards Evaluating the Robustness of Neural Networks. IEEE S&P 2017. DOI: 10.1109/SP.2017.41.
3. Croce & Hein. Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks. ICML 2020.
4. Moosavi-Dezfooli et al. Universal Adversarial Perturbations. CVPR 2017.
5. Dai et al. InstructBLIP: Towards General-purpose Vision-Language Models with Instruction Tuning. NeurIPS 2023.
6. Li et al. BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models. ICML 2023.
7. Dong et al. How Robust Is Google’s Bard to Adversarial Image Attacks? arXiv:2309.11751, 2023.
8. Zhang et al. Improving Adversarial Transferability in MLLMs via Dynamic Vision-Language Alignment Attack. 2025.
9. QAVA: Query-Agnostic Visual Attack to Large Vision-Language Models. 2025.
10. IPGA: Enhancing Targeted Adversarial Attacks on LVLMs via Intermediate Projector. 2025.
11. The Security Threat of Compressed Projectors in Large Vision-Language Models. EMNLP Findings 2025.
12. Schlarmann & Hein. On the Adversarial Robustness of Multi-Modal Foundation Models. ICCV Workshops 2023. arXiv:2308.04352.
13. Zhao et al. On Evaluating Adversarial Robustness of Large Vision-Language Models. NeurIPS 2023. arXiv:2305.16934.
14. Mao et al. ($M^3$): Understanding Adversarial Robustness of Multimodal Large Language Models. 2024.
15. Radford et al. Learning Transferable Visual Models From Natural Language Supervision (CLIP). ICML 2021.
16. Liu et al. Improved Baselines with Visual Instruction Tuning (LLaVA-1.5). CVPR 2024.
17. Bai et al. Qwen2.5-VL Technical Report. arXiv:2502.13923, 2025.
18. Efron & Tibshirani. An Introduction to the Bootstrap. Chapman & Hall, 1993.
19. Goyal et al. Making the V in VQA Matter: Elevating the Role of Image Understanding. CVPR 2017.
20. Huang et al. Effective and Efficient Adversarial Detection for Vision-Language Models via A Single Vector (NEARSIDE). arXiv:2410.22888, 2024.
21. TRACER: Transformer-based Digital Forensics Framework for Detecting and Reconstructing Adversarial Attacks in Vision-Language Models. IJIST, 2026. DOI: 10.33411/ijist/2071.
22. F3: Fighting Fire with Fire: A Training-free and Efficient Visual Adversarial Example Purification Method in LVLMs. ACM MM 2025. arXiv:2506.01064.
23. Intriguing Properties of Large Language and Vision Models. arXiv:2410.04751, 2024.
24. Beyond Semantics: Rediscovering Spatial Awareness in Vision-Language Models. arXiv:2503.17349, 2025.
25. Set-LLM: A Permutation-Invariant LLM. arXiv:2505.15433, 2025.
26. Zaheer et al. Deep Sets. NeurIPS 2017. arXiv:1703.06114.
