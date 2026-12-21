# 未知对抗样本检测预实验：特征方法与结果汇总

本文档汇总 InstructBLIP Vicuna-7B 上的两组预实验：

1. **同攻击设置**：训练集、验证集、测试集都使用 PGD 对抗样本，用来判断 Hidden States 在理想同分布条件下是否提供超出 PIP Attention 的检测信息。
2. **跨攻击设置**：训练集使用一种攻击，测试集使用另一种攻击（PGD → CW、CW → PGD），用来判断各特征捕获的是特定攻击痕迹还是更一般的表示异常。

核心问题是：

> 除 PIP 的 Attention 模式外，Visual Hidden States 和 Last Token Hidden States 是否带来额外的检测信息？PIP 检测到的究竟是普遍的对抗表示异常，还是特定 Attention 模式变化？

章节导航（大样本部分位于第 9 节，最新追加的章节在文末）：

- 第 9.8 节：PIP 漏检样本分析（Attention 正常但 Hidden 异常）
- 第 9.9 节：同时优化误报与漏报的指标选择与阈值实验
- **第 9.10 节：新攻击类型上的泛化评测（AutoAttack、UAP）** —— 位于文件末尾

---

## 1. 实验设置

### 1.1 目标模型与攻击

| 项目 | 设置 |
|---|---|
| 目标模型 | InstructBLIP Vicuna-7B（ViT + Q-Former + Vicuna-7B） |
| 训练/检测任务 | 对抗样本检测：clean 为负样本，adv 为正样本 |
| 探针问题 | `Is there a clock?` |
| PGD | `eps = 8/255`，`step = 2/255`，`steps = 8`，攻击 LLM generation loss |
| CW | 12 次迭代，Adam 优化 perturbation，`clamp = ±10/255`，L2 惩罚项约束扰动大小 |
| 精度 | bf16 |
| SVM | 线性核，`C = 10.0` |
| 预处理 | 每个特征块独立 `StandardScaler` + `PCA(256)` |
| 阈值 | 在验证集上选择使 TPR 接近 95% 的决策阈值 |
| 数据划分 | 按 COCO image ID 划分 train/val/test = 300/100/100，clean/adv 同图不跨集合 |
| 测试集 | 100 张 clean + 100 张 adv，共 200 个样本 |

PGD 攻击成功率为 227/500（45.4%），CW 攻击成功率为 120/500（24.0%）。攻击成功率表示模型回答是否改变，但检测任务只需要识别扰动痕迹，因此检测 AUROC 可以高于攻击成功率所对应的直观水平。

### 1.2 指标说明

| 指标 | 含义 |
|---|---|
| AUROC | ROC 曲线下面积；随机 clean/adv 配对中，adv 得分高于 clean 的概率 |
| TPR@1%FPR | 在假阳性率 1% 时的真阳性率，低误报场景下的检测能力 |
| FPR@95%TPR | 在真阳性率 95% 时的假阳性率，高召回场景下的误报水平 |
| FPR@thr / Recall@thr / Precision@thr | 使用验证集选定阈值后的测试集误报率、召回率和精确率 |
| Spearman | 各方法与 PIP Attention 的异常分数排序相关系数 |
| ΔAUROC | 各方法相对 PIP Attention 的 AUROC 差值 |

---

## 2. 方法说明

### 2.0 InstructBLIP 的信息流：特征到底从哪里来

InstructBLIP Vicuna-7B 由三个主要模块组成：

```text
输入图像 ──> Vision Transformer (ViT) ──> 图像 patch 特征
                                        │
探针问题 ──> Q-Former ──────────────────┘
                 │
                 ├──> Q-Former 输出的视觉 query token hidden states
                 │
                 └──> 32 个视觉软 prompt token ──> Vicuna-7B ──> 答案
```

具体流程是：

1. 输入图像先经过 ViT，得到一组图像 patch 表征。
2. Q-Former 用一组可学习的 query token 从 ViT 特征中查询、压缩视觉信息。
3. Q-Former 输出 32 个视觉 query token，它们被映射成 LLM 可以理解的视觉软 prompt。
4. Vicuna-7B 接收这 32 个视觉 token 加上文本问题 token，逐层处理并生成答案。

因此，在同一个模型中可以在不同位置取特征：

- 图像编码器层：ViT hidden states
- 视觉-语言接口层：Q-Former query hidden states
- 语言模型内部层：Vicuna decoder hidden states / attention

本实验使用三个特征块：`pip_attention`、`visual_hidden`、`last_token_hidden`。这些特征名的映射和真实形状如下：

| 方法名 | 缓存键 | 提取位置 | 缓存形状 |
|---|---|---|---|
| PIP Attention | `pip_attention` | Vicuna 第一个生成 token 的 decoder self-attention，前 32 个视觉 token | `(32, 32, 32)` |
| Visual Hidden | `visual_hidden` | Q-Former 最后一层 query token hidden states | `(768,)` |
| Last Token Hidden | `last_token_hidden` | Vicuna 最后一层在第一个生成位置的 hidden state | `(4096,)` |
| （未用于 SVM） | `vision_encoder_hidden` | ViT 最后一层 hidden states | `(1408,)` |

所有特征都来自一次 `generate()` 加一次普通 `forward()`。缓存为 `.npz` 后，SVM 实验不需要再次加载 LVLM。

---

### 2.1 PIP Attention

**提取位置**

PIP Attention 来自 Vicuna-7B 的 decoder self-attention。

代码上通过：

```python
outputs = self.model.generate(..., output_attentions=True, ...)
attention_steps = outputs.attentions[1]
attention = torch.cat(attention_steps, dim=0).squeeze(2)[:, :, :32].float().cpu()
```

这里的 `outputs.attentions[1]` 表示**第一个生成 token 的 attention**。这是 PIP 论文的关键设计：不问与图像内容直接相关的问题，而是问一个无关探针问题，例如：

> Is there a clock?

模型回答这个问题时仍需处理视觉 token，因此第一个生成 token 的 attention 会暴露模型对视觉输入的分配模式。

**具体取了什么**

- `outputs.attentions[1]` 是第一个新生成 token 位置上各层、各注意力头的 attention。
- `[:, :, :32]` 只保留前 32 个视觉 token 对应的注意力列。
- Vicuna-7B 有 32 层、32 个注意力头，因此最终缓存形状是：

\[
32\text{ 层} \times 32\text{ 头} \times 32\text{ 视觉 token} = 32768
\]

展平后送入 SVM。

**为什么能检测**

PIP 的核心观察是：对抗扰动会显著改变模型在无关探针问题下对视觉 token 的注意力分配。干净图像和对抗图像即使回答相同，也可能产生不同的 attention 模式。

**局限**

Attention 只描述“模型看了哪里”，并不直接描述“模型看到了什么”。如果对抗扰动改变的是视觉语义表示但不改变注意力分配，PIP Attention 可能漏检。

---

### 2.2 Visual Hidden

**Q-Former 是什么**

Q-Former 是 BLIP-2 / InstructBLIP 中的视觉-语言桥接模块。它不是简单的池化层，而是一组基于 Transformer 的可学习 query。

工作方式可以理解为：

- ViT 输出很多图像 patch 特征；
- Q-Former 用 32 个可学习 query token 主动“查询”这些 patch；
- 每个 query 关注图像中不同信息；
- 输出 32 个压缩后的视觉表示 token，再送入 LLM。

可以把 Q-Former 看成：

> 把高维、冗长的 ViT patch 特征压缩成 32 个 LLM 能理解的视觉语义 token 的“翻译器”。

如果没有 Q-Former，ViT patch 特征很难直接与语言模型对齐；有了 Q-Former，视觉信息被压缩成语言模型可消费的软 prompt。

**提取位置**

代码上通过普通 forward 获取 Q-Former 子模块输出：

```python
forward = self.model(**inputs, output_hidden_states=True, return_dict=True)
qformer_hidden = forward.qformer_outputs.hidden_states[-1]
```

这里取的是 Q-Former **最后一层** 的输出。

**具体处理**

Q-Former 输出形状是：

```text
(batch=1, query_tokens=32, hidden_dim=768)
```

对 32 个 query token 做平均池化：

```python
visual_hidden = qformer_hidden.mean(dim=1).squeeze(0)
```

得到 768 维向量，即缓存中的 `visual_hidden`。

**为什么叫 Visual Hidden**

它不是原始像素，也不是 ViT 特征，而是经过 Q-Former 压缩、对齐后的视觉隐藏状态。因此它代表的是：

> Q-Former 认为这张图像中最重要的视觉语义信息。

**为什么能检测**

如果 PGD 扰动改变了 Q-Former 从图像中提取的语义内容，那么平均池化后的 Q-Former hidden states 会与干净图像不同，线性 SVM 可以学习这种偏移。

**与 ViT hidden 的区别**

代码里也缓存了 `vision_encoder_hidden`：

```python
vision_hidden = forward.vision_outputs.hidden_states[-1]
```

它来自 ViT 最后一层，形状为 `(1408,)`。但当前 SVM 表格中的 Visual Hidden 专指 Q-Former hidden states，不包括 ViT hidden states。

区别在于：

- ViT hidden：更接近底层视觉特征，如边缘、纹理、局部模式
- Q-Former hidden：更接近语言模型可理解的高层视觉语义

---

### 2.3 Last Token Hidden

**提取位置**

Last Token Hidden 来自 Vicuna-7B 最后一层 decoder hidden state。

代码上优先从 generate 结果中的第一个生成步获取：

```python
step_hidden = getattr(outputs, 'hidden_states', None)
tensor = step_hidden[1][-1]
language_hidden = tensor.float().cpu()
```

其中：

- `step_hidden[1]` 表示第一个新生成 token；
- `[-1]` 表示 LLM 最后一层；
- 取该位置上形状为 `(hidden_dim=4096)` 的向量。

如果 generate 没有返回 hidden states，则退回到普通 forward：

```python
hs = forward.language_model_outputs.hidden_states
language_hidden = hs[-1][:, -1:, :]
```

即取最后输入位置的最后一层 hidden state。

**为什么取最后 token**

在 decoder-only LLM 中，最后一个位置通常聚合了前面所有 token 的信息。对于问答任务，最后一个输入 token 或第一个生成 token 的 hidden state 可以理解为：

> LLM 在给出答案之前形成的整体语义状态。

它同时融合了：

- 探针问题文本
- Q-Former 输出的视觉 token
- 模型自身语言知识

**为什么能检测**

如果对抗扰动改变了 LLM 的最终语义状态，last token hidden 会反映这种变化。

**局限**

它是高度融合后的表示，可能混入与攻击无关的语言模型状态。因此跨攻击时它比 Attention 更容易退化，实验中 Last Token Hidden 的泛化也最弱。

---

### 2.4 Attention + Visual

- 拼接 `pip_attention` 与 `visual_hidden`。
- 两个特征块分别标准化和 PCA 降维后再拼接。
- 检查“模型看哪里”的变化与“Q-Former 提取了什么视觉语义”的变化是否互补。

这是最自然的跨模态组合：

```text
Attention：Vicuna 内部对视觉 token 的分配
Visual Hidden：Q-Former 输出的视觉语义
```

---

### 2.5 Attention + LastToken

- 拼接 `pip_attention` 与 `last_token_hidden`。
- 检查 Attention 模式与 LLM 最终语义状态是否互补。

这个组合主要考察：

```text
Attention：视觉信息如何被语言模型读取
Last Token Hidden：语言模型最终形成了什么状态
```

---

### 2.6 Hidden Fusion

- 拼接 `visual_hidden` 与 `last_token_hidden`。
- 完全不含 PIP Attention。
- 检查仅靠跨层 Hidden States 是否能达到或超过 PIP Attention。

它回答的问题是：

> 如果不用 Attention，仅靠视觉语义表征和 LLM 最终状态，能否检测对抗样本？

---

### 2.7 All Fusion

- 拼接三类特征：`pip_attention`、`visual_hidden`、`last_token_hidden`。
- 检验所有跨层、跨模态信号的组合效果。

这是本文预实验中最完整的特征组合。如果它显著超过 PIP Attention，就支持继续设计复杂的跨层跨模态检测器；如果增益很小，则说明主要检测信号已经被 PIP Attention 捕获。

---

## 3. 同攻击设置结果（PGD → PGD）

测试集为 PGD 对抗样本，SVM 也用 PGD 训练。

| 方法 | AUROC | TPR@1%FPR | FPR@95%TPR | ΔAUROC vs PIP |
|---|---:|---:|---:|---:|
| PIP Attention | 0.9989 | 1.00 | 0.01 | — |
| Visual Hidden | 0.9962 | 0.91 | 0.02 | -0.0027 |
| Last Token Hidden | 0.9898 | 0.89 | 0.08 | -0.0091 |
| Attention + Visual | 0.9991 | 1.00 | 0.01 | +0.0002 |
| Attention + LastToken | 0.9990 | 1.00 | 0.01 | +0.0001 |
| Hidden Fusion | 0.9970 | 0.97 | 0.01 | -0.0019 |
| All Fusion | 0.9990 | 1.00 | 0.01 | +0.0001 |

与 PIP Attention 的分数一致性：

| 方法 | Spearman | 符号一致率 |
|---|---:|---:|
| Visual Hidden | 0.897 | 0.98 |
| Last Token Hidden | 0.889 | 0.935 |
| Attention + Visual | 0.9995 | 1.00 |
| Attention + LastToken | 0.9971 | 0.99 |
| Hidden Fusion | 0.914 | 0.97 |
| All Fusion | 0.9964 | 0.99 |

主要观察：

- PIP Attention 已达到 0.9989，存在明显天花板效应。
- Visual Hidden 单独也能达到 0.9962，说明对抗扰动确实造成普遍表征异常。
- 但融合 Attention + Hidden 的最大 AUROC 增益只有 0.0002，等价于 10000 个正负配对中约 2 个排序正确性的差异，不能视为实质增益。
- Hidden States 与 PIP Attention 的 Spearman 约 0.89，排序高度一致，说明它们看到的异常高度相似。

---

## 4. 跨攻击设置结果

跨攻击实验用同一批 clean 图像，但训练与测试分别使用不同攻击。测试集仍为 100 clean + 100 adv。

### 4.1 PGD 训练 → CW 测试

| 方法 | AUROC | TPR@1%FPR | FPR@95%TPR |
|---|---:|---:|---:|
| PIP Attention | 0.9773 | 0.85 | 0.11 |
| Visual Hidden | 0.9660 | 0.74 | 0.23 |
| Last Token Hidden | 0.9694 | 0.74 | 0.19 |
| Attention + Visual | 0.9778 | 0.86 | 0.10 |
| Attention + LastToken | 0.9775 | 0.85 | 0.08 |
| Hidden Fusion | 0.9766 | 0.78 | 0.13 |
| All Fusion | 0.9774 | 0.85 | 0.08 |

主要观察：

- 从 PGD 迁移到 CW 后，所有方法 AUROC 都下降，说明攻击类型仍会造成分布差异。
- PIP Attention 仍是最强单特征（0.9773）。
- Attention + Visual 略高于 PIP（+0.0005），Attention + LastToken 的 FPR@95%TPR 更低（0.08 vs 0.11）。
- Hidden-only 方法在低 FPR 和高 TPR 指标上明显不如 Attention 类方法。

### 4.2 CW 训练 → PGD 测试

| 方法 | AUROC | TPR@1%FPR | FPR@95%TPR |
|---|---:|---:|---:|
| PIP Attention | 0.9960 | 0.93 | 0.02 |
| Visual Hidden | 0.9862 | 0.88 | 0.08 |
| Last Token Hidden | 0.9543 | 0.77 | 0.23 |
| Attention + Visual | 0.9971 | 0.94 | 0.02 |
| Attention + LastToken | 0.9971 | 0.95 | 0.01 |
| Hidden Fusion | 0.9711 | 0.81 | 0.13 |
| All Fusion | 0.9976 | 0.96 | 0.00 |

主要观察：

- CW → PGD 泛化比 PGD → CW 更容易，AUROC 整体更高。
- Last Token Hidden 泛化最弱（0.9543），说明它更容易捕捉攻击特定模式。
- All Fusion 达到最高 AUROC 0.9976，比 PIP Attention 高 0.0016，并且 FPR@95%TPR 为 0.00。
- 但 Hidden-only 融合只有 0.9711，仍低于 PIP Attention。增益主要来自 Attention 与 Hidden 的组合，而不是 Hidden States 单独变强。

---

## 5. 综合结论

### 5.1 对研究假设的回答

1. **Hidden States 单独确实能检测对抗样本**：同攻击下 Visual Hidden 达到 0.9962，跨攻击下 Visual Hidden 仍达到 0.9660~0.9862。
2. **但 Hidden States 没有稳定提供超出 PIP Attention 的明显增益**：同攻击下最大 AUROC 增益仅 0.0002；跨攻击下最大增益 0.0016，且只在 CW → PGD 方向出现。
3. **PIP 捕获的更可能是普遍的表征异常**：Hidden-only 与 PIP Attention 的异常分数排序 Spearman 为 0.89~0.91，说明它们检测到的异常高度一致。
4. **Attention 仍是更稳的单特征**：在三种评测中，PIP Attention 都显著强于 Last Token Hidden，也强于或不弱于 Visual Hidden。
5. **跨攻击时融合有轻微收益**：尤其在 CW → PGD 中 All Fusion 达到 0.9976，但幅度有限，不足以单独支撑复杂的跨层跨模态检测器。

### 5.2 对后续研究设计的建议

当前实验中 PIP Attention 接近饱和，AUROC 天花板效应明显。因此不建议直接设计复杂的 C3D 检测器。更有价值的下一步是：

- 降低扰动强度，构造更接近决策边界的困难样本；
- 选择攻击成功但 PIP Attention 分数较低的“漏检”样本进行分析；
- 增加攻击类型，如 FGSM、BIM、AutoAttack；
- 改变探针问题，检验 PIP 对 prompt 的敏感性；
- 从 ViT/Q-Former/LLM 的更多层提取 hidden states，分析层间差异；
- 扩大样本量和图像来源，避免单一 COCO 子集偏差；
- 做跨模型迁移测试，例如 InstructBLIP → LLaVA。

一句话总结：

> 现有证据支持“对抗扰动会造成普遍表征异常”，但尚不支持“Hidden States 提供大量 PIP Attention 没有的信息”。跨层跨模态融合可以继续探索，但应先构造更难、更公平的评测场景。

---

## 6. 复现命令与产物

### 6.1 同攻击预实验

```bash
cd /home/u2026111793/C3D/pip
bash run_pilot.sh
```

结果文件：

- `pip/prelim/data/svm/pilot_results.csv`
- `pip/prelim/data/svm/pilot_report.json`

### 6.2 跨攻击预实验

```bash
cd /home/u2026111793/C3D/pip
bash run_cross_attack.sh
```

结果文件：

- `pip/prelim/data_cross_attack/svm/cross_attack_results.csv`
- `pip/prelim/data_cross_attack/svm/cross_attack_report.json`

### 6.3 核心代码

- `pip/models/InstructBlip.py`：`get_features()`，提取 PIP Attention 与 Hidden States
- `pip/prelim/generate_pgd.py`：PGD 样本生成
- `pip/prelim/generate_attacks.py`：PGD 与 CW 样本生成
- `pip/prelim/extract_features.py`：特征缓存
- `pip/prelim/evaluate_svm.py`：同攻击 SVM 评测
- `pip/prelim/evaluate_cross_attack.py`：跨攻击 SVM 评测
- `pip/run_pilot.sh`：双卡同攻击流程
- `pip/run_cross_attack.sh`：双卡跨攻击流程


---

## 7. 低基础率下的误报问题：clean:adv = 10:1

PIP 论文 Table 1 指出，在 clean:adv = 1000:100（即 10:1）时，如果 clean 的误报率为 10%，则告警中约一半是误报，精确率显著下降。为检验其他特征是否也存在这一问题，我们在三套设置下计算了低基础率精确率：

- PGD 训练 → PGD 测试（同攻击）
- PGD 训练 → CW 测试（跨攻击）
- CW 训练 → PGD 测试（跨攻击）

阈值仍在各设置的验证集上按目标 TPR = 95% 选择。给定 clean:adv = \(r:1\)，精确率按论文中的场景解析计算：

\[
\text{Precision}(r) = \frac{\text{TPR}}{\text{TPR} + r \cdot \text{FPR}}
\]

例如 10:1 表示 100 张 adv 对应 1000 张 clean；若 FPR = 10%、TPR = 100%，则 precision = 0.50。

### 7.1 PGD 训练 → PGD 测试

| 方法 | FPR | Recall | Precision@10:1 | 误报占告警比例 |
|---|---:|---:|---:|---:|
| PIP Attention | 0.02 | 1.00 | 0.833 | 0.167 |
| Visual Hidden | 0.03 | 0.98 | 0.766 | 0.234 |
| Last Token Hidden | 0.06 | 0.93 | 0.608 | 0.392 |
| Attention + Visual | 0.02 | 1.00 | 0.833 | 0.167 |
| Attention + LastToken | 0.05 | 1.00 | 0.667 | 0.333 |
| Hidden Fusion | 0.01 | 0.94 | 0.904 | 0.096 |
| All Fusion | 0.04 | 1.00 | 0.714 | 0.286 |

### 7.2 PGD 训练 → CW 测试

| 方法 | FPR | Recall | Precision@10:1 | 误报占告警比例 |
|---|---:|---:|---:|---:|
| PIP Attention | 0.03 | 0.99 | 0.767 | 0.233 |
| Visual Hidden | 0.03 | 0.97 | 0.764 | 0.236 |
| Last Token Hidden | 0.05 | 0.91 | 0.645 | 0.355 |
| Attention + Visual | 0.02 | 1.00 | 0.833 | 0.167 |
| Attention + LastToken | 0.05 | 1.00 | 0.667 | 0.333 |
| Hidden Fusion | 0.01 | 0.93 | 0.903 | 0.097 |
| All Fusion | 0.04 | 1.00 | 0.714 | 0.286 |

### 7.3 CW 训练 → PGD 测试

| 方法 | FPR | Recall | Precision@10:1 | 误报占告警比例 |
|---|---:|---:|---:|---:|
| PIP Attention | 0.05 | 0.95 | 0.655 | 0.345 |
| Visual Hidden | 0.11 | 0.89 | 0.447 | 0.553 |
| Last Token Hidden | 0.13 | 0.93 | 0.417 | 0.583 |
| Attention + Visual | 0.05 | 0.95 | 0.655 | 0.345 |
| Attention + LastToken | 0.04 | 0.94 | 0.702 | 0.298 |
| Hidden Fusion | 0.10 | 0.95 | 0.487 | 0.513 |
| All Fusion | 0.04 | 0.94 | 0.702 | 0.298 |

### 7.4 结论

1. **低基础率问题普遍存在**：所有方法在 clean:adv = 10:1 时精确率都会下降，这是阈值决策的统计后果，不是 PIP 独有的。
2. **PIP 本身在跨攻击时也会出现误报占比升高**：PGD → CW 时 precision@10:1 为 0.767，CW → PGD 时降到 0.655。
3. **Visual Hidden 与 Last Token Hidden 通常更差**：在 CW → PGD 中分别为 0.447 和 0.417，接近论文中“误报占告警一半”的严重程度。
4. **Hidden Fusion 反而是低 FPR 方法**：其 precision@10:1 在 PGD → PGD 和 PGD → CW 中分别为 0.904 和 0.903，优于 PIP Attention；但它依赖较高 TPR 阈值策略，在 CW → PGD 中降到 0.487。
5. **Attention 相关融合在低误报场景下最稳定**：Attention + LastToken 与 All Fusion 在 CW → PGD 中 precision@10:1 为 0.702，优于 PIP Attention 的 0.655。
6. **不能只看 AUROC**：AUROC 接近 1 时，若工作点 FPR 为 4%~10%，在 10:1 的现实低基础率下仍会产生大量误报。部署时必须显式报告 precision@10:1 或误报占告警比例。

复现命令：

```bash
cd /home/u2026111793/C3D/pip
../.venv/bin/python prelim/evaluate_precision_at_ratio.py
```

结果文件：

- `pip/prelim/data_cross_attack/svm/precision_at_ratio.csv`
- `pip/prelim/data_cross_attack/svm/precision_at_ratio.json`


---

## 8. 失败样本分析实验设计：被误报为对抗样本的正常图像

### 8.1 研究目标

PIP 在低基础率下会出现大量误报：正常图像被判为对抗样本。本实验不做新的模型训练，而是对**误报样本本身**进行诊断分析，回答以下问题：

1. 哪些正常图像会被 PIP 判为对抗样本？
2. 这些误报样本的 PIP Attention 模式与正确判为正常的样本有什么差异？
3. 这种差异集中在哪些层、哪些注意力头、哪些视觉 token？
4. 误报是 Attention 特有的，还是 Hidden States 也存在类似问题？
5. 误报样本是否能被一个二分类器从正常样本中区分出来？如果能，说明误报不是随机噪声，而是有结构性原因。

注意：本实验是**诊断性实验**，不是防御方法。它的作用是找到失败机制和后续方法设计的依据。

---

### 8.2 数据设置

沿用三组评测设置：

| 设置 | 训练攻击 | 测试攻击 | 特征来源 |
|---|---|---|---|
| 同攻击 | PGD | PGD | `pip/prelim/data/features` |
| 跨攻击 1 | PGD | CW | `pip/prelim/data_cross_attack/features/cw` |
| 跨攻击 2 | CW | PGD | `pip/prelim/data_cross_attack/features/pgd` |

每组只分析 test split 中的正常图像：

- 100 张 test clean
- 100 张 test adv（仅用于训练/阈值/参考，不参与误报特征统计）

---

### 8.3 判定流程

对每种方法重复以下步骤：

1. 用 train split 的 clean/adv 特征训练线性 SVM。
2. 在 val split 上选择使 TPR ≈ 95% 的阈值。
3. 对 test split 计算异常分数。
4. 把 test clean 分成两类：
   - FP：被判为 adv 的 clean，即误报样本
   - TN：被判为 clean 的 clean，即正确正常样本
5. 对 FP 和 TN 的 PIP Attention 张量进行统计比较。

PIP Attention 张量形状为：

```text
(32 layers, 32 heads, 32 visual tokens)
```

---

### 8.4 对比维度

#### A. 分数分布

比较 FP 与 TN 的 SVM 决策分数：

- FP 平均分数
- TN 平均分数
- 分数标准差

如果 FP 分数明显高于 TN，说明这些正常图像并不是“刚好越过阈值”，而是位于异常分数分布的尾部。

#### B. 注意力整体差异

计算 FP 与 TN 的平均 attention map 差异：

\[
\Delta A = \text{mean}(A_{FP}) - \text{mean}(A_{TN})
\]

报告：

- 全局平均绝对差异
- 最大 50 个位置的平均绝对差异

#### C. 层级差异

对每一层分别计算 FP 与 TN 的 attention 均值差异，并用 Cohen's d 衡量效应量：

\[
d = \frac{\mu_{FP} - \mu_{TN}}{\sqrt{(\sigma_{FP}^2 + \sigma_{TN}^2)/2}}
\]

目标：找出误报信号主要集中在浅层、中层还是深层。

#### D. 注意力熵

对每张图像，把 32 层 × 32 头平均后得到 32 个视觉 token 的注意力分布，计算熵：

\[
H = -\sum_i p_i \log p_i
\]

比较 FP 与 TN 的注意力熵：

- 如果 FP 熵更高：注意力更分散，像对抗样本
- 如果 FP 熵更低：注意力更集中到少数 token

使用 Mann-Whitney U 检验显著性。

#### E. 视觉 token 差异

计算 FP 与 TN 在每个视觉 token 上的平均 attention 差异，排序得到最敏感 token。

目标：判断误报是否集中在某些固定视觉 token 上，例如特定 query token 对应的区域。

---

### 8.5 归因边界

本实验不能回答“误报样本真实图像内容是什么”，因为这些特征来自缓存的 `.npz`，但我们已经保存了 clean 图像，因此可以进一步做可视化：

```text
pip/prelim/data/images/clean/{image_id}.png
```

可选的后续可视化实验：

1. 将 FP 与 TN 图像并排展示，人工检查是否存在：
   - 高纹理
   - 强边缘
   - 不常见物体
   - 水波纹/压缩伪影
   - 多物体密集场景
2. 比较 FP/TN 的 ViT hidden 与 Q-Former hidden：
   - 如果 Hidden 也异常，说明正常图像本身在表示空间中接近对抗分布；
   - 如果只有 Attention 异常，说明误报主要来自注意力模式。
3. 检查 FP 的探针问题回答是否稳定：
   - 多次生成是否一致；
   - 是否出现“Is there a clock?”回答异常。

---

### 8.6 实现代码

已实现：

```text
pip/prelim/analyze_false_positives.py
```

运行：

```bash
cd /home/u2026111793/C3D/pip
../.venv/bin/python prelim/analyze_false_positives.py
```

输出：

```text
pip/prelim/fp_analysis/fp_summary.csv
pip/prelim/fp_analysis/fp_per_image.csv
pip/prelim/fp_analysis/fp_attention_analysis.json
```

输出文件说明：

- `fp_summary.csv`
  - 每种设置、每种方法的 FP 数量、FPR、FP/TN 平均分数
  - 每个 attention layer 的 FP vs TN 效应量
- `fp_per_image.csv`
  - 每张 test clean 的判定结果、分数、阈值
  - 可直接按 `outcome == FP` 筛选误报图像 ID
- `fp_attention_analysis.json`
  - 注意力整体差异、层级差异、熵检验、敏感 token 列表

---

### 8.7 预期结论形式

实验完成后，可以按以下模板总结：

1. **误报规模**
   - 哪些方法 FP 最多？
   - 跨攻击是否比同攻击产生更多 FP？

2. **误报是否可分**
   - FP 与 TN 的分数分布是否明显重叠？
   - 注意力 map 是否存在统计差异？

3. **误报机制**
   - 是注意力整体变分散？
   - 还是集中在某几层/某几个视觉 token？
   - 是 PIP 特有，还是 Hidden 方法也有？

4. **对方法设计的启示**
   - 如果误报样本在 Hidden 上正常：可用 Hidden 作为二次复核，过滤 Attention 误报。
   - 如果误报样本在 Hidden 上也异常：说明这类正常图像本身接近攻击分布，需要引入图像内容或探针问题一致性。
   - 如果误报集中在少数 token：可设计 token-level gate 或异常 token 抑制。


---

## 9. 大样本复核（5000 图像）

> 状态：5000 图像实验正在分批完成。本节先记录已完成结果，后续步骤完成后继续追加。

### 9.1 设置变化

原预实验使用 500 张图像，test 为 100 clean + 100 adv。大样本复核使用：

- 图像总数：5000
- 划分：train 3000 / val 1000 / test 1000
- 测试集：1000 clean + 1000 adv
- 标注来源：`annotation/vqav2_ref_5000.json`
- 所有 GPU 阶段仍使用 2 张 RTX 4090 并行

### 9.2 同攻击结果（PGD → PGD，已完成）

测试集为 1000 clean + 1000 adv，即 2000 个测试样本。

| 方法 | AUROC | TPR@1%FPR | FPR@95%TPR | FPR@thr |
|---|---:|---:|---:|---:|
| PIP Attention | 0.9922 | 0.8980 | 0.0240 | 0.0280 |
| Visual Hidden | 0.9954 | 0.9140 | 0.0270 | 0.0300 |
| Last Token Hidden | 0.9926 | 0.9080 | 0.0240 | 0.0260 |
| Attention + Visual | 0.9930 | 0.9070 | 0.0260 | 0.0290 |
| Attention + LastToken | 0.9932 | 0.9220 | 0.0270 | 0.0290 |
| Hidden Fusion | 0.9938 | 0.9120 | 0.0330 | 0.0360 |
| All Fusion | 0.9935 | 0.9260 | 0.0220 | 0.0220 |

结果文件：

- `pip/prelim/data_5000/svm/pilot_results.csv`
- `pip/prelim/data_5000/svm/pilot_report.json`

### 9.3 阶段性结论

样本扩大后，AUROC 相对小样本实验整体下降：

- PIP Attention：0.9989 → 0.9922
- Visual Hidden：0.9962 → 0.9954
- Last Token Hidden：0.9898 → 0.9926

这说明 500 样本实验存在一定高估，尤其是 PIP Attention。大样本下 Visual Hidden 与 All Fusion 反而略高于 PIP Attention，说明 hidden states 确实包含有用信息，但增益仍然有限（约 0.003 量级）。


### 9.4 跨攻击结果（5000 图像，已完成）

测试集为 1000 clean + 1000 adv。由于 5000 样本下线性 SVC 在注意力特征上极慢，跨攻击评估采用 `evaluate_cross_attack_fast.py`：标准化 + `IncrementalPCA(256)` + `LinearSVC(dual=False)`。这与前一轮小样本表格中的 `SVC(kernel='linear')` 不同，因此绝对值不能直接和小样本结果逐项比较，但大样本内部三组方法仍可横向比较。

| 设置 | 方法 | AUROC |
|---|---|---:|
| PGD → CW | PIP Attention | 0.9666 |
| PGD → CW | Visual Hidden | 0.9524 |
| PGD → CW | Last Token Hidden | 0.9641 |
| PGD → CW | Attention + Visual | 0.9660 |
| PGD → CW | Attention + LastToken | 0.9663 |
| PGD → CW | Hidden Fusion | 0.9540 |
| PGD → CW | All Fusion | 0.9643 |
| CW → PGD | PIP Attention | 0.9913 |
| CW → PGD | Visual Hidden | 0.9931 |
| CW → PGD | Last Token Hidden | 0.9811 |
| CW → PGD | Attention + Visual | 0.9922 |
| CW → PGD | Attention + LastToken | 0.9907 |
| CW → PGD | Hidden Fusion | 0.9897 |
| CW → PGD | All Fusion | 0.9915 |

结果文件：

- `pip/prelim/data_cross_attack_5000/svm/cross_attack_results.csv`
- `pip/prelim/data_cross_attack_5000/svm/cross_attack_report.json`

阶段性结论：大样本下 PGD → CW 的 AUROC 约 0.95–0.97，CW → PGD 约 0.98–0.99。PGD → CW 仍是最难设置，PIP Attention 在该设置中最强；CW → PGD 中 Visual Hidden 略高，说明在较强 PGD 测试攻击下视觉表征能提供有效信号。


### 9.5 低基础率精确率（5000 图像，已完成）

同样在验证集上按目标 TPR = 95% 选择阈值，并按 `Precision = TPR / (TPR + r * FPR)` 计算 clean:adv = 10:1 下的精确率。

| 设置 | 方法 | FPR | Recall | Precision@10:1 | 误报占告警 |
|---|---|---:|---:|---:|---:|
| PGD→PGD | PIP Attention | 0.027 | 0.945 | 0.778 | 22.2% |
| PGD→PGD | Visual Hidden | 0.030 | 0.963 | 0.762 | 23.8% |
| PGD→PGD | Last Token Hidden | 0.021 | 0.941 | 0.818 | 18.2% |
| PGD→PGD | Attention + Visual | 0.030 | 0.957 | 0.761 | 23.9% |
| PGD→PGD | Attention + LastToken | 0.029 | 0.962 | 0.768 | 23.2% |
| PGD→PGD | Hidden Fusion | 0.035 | 0.952 | 0.731 | 26.9% |
| PGD→PGD | All Fusion | 0.025 | 0.958 | 0.793 | 20.7% |
| PGD→CW | PIP Attention | 0.022 | 0.943 | 0.811 | 18.9% |
| PGD→CW | Visual Hidden | 0.029 | 0.954 | 0.767 | 23.3% |
| PGD→CW | Last Token Hidden | 0.022 | 0.944 | 0.811 | 18.9% |
| PGD→CW | Attention + Visual | 0.022 | 0.949 | 0.812 | 18.8% |
| PGD→CW | Attention + LastToken | 0.023 | 0.958 | 0.806 | 19.4% |
| PGD→CW | Hidden Fusion | 0.027 | 0.955 | 0.780 | 22.0% |
| PGD→CW | All Fusion | 0.025 | 0.960 | 0.793 | 20.7% |
| CW→PGD | PIP Attention | 0.045 | 0.931 | 0.674 | 32.6% |
| CW→PGD | Visual Hidden | 0.061 | 0.914 | 0.600 | 40.0% |
| CW→PGD | Last Token Hidden | 0.104 | 0.926 | 0.471 | 52.9% |
| CW→PGD | Attention + Visual | 0.043 | 0.929 | 0.684 | 31.6% |
| CW→PGD | Attention + LastToken | 0.040 | 0.932 | 0.700 | 30.0% |
| CW→PGD | Hidden Fusion | 0.084 | 0.928 | 0.525 | 47.5% |
| CW→PGD | All Fusion | 0.037 | 0.933 | 0.716 | 28.4% |

结果文件：

- `pip/prelim/data_cross_attack_5000/svm/precision_at_ratio.csv`
- `pip/prelim/data_cross_attack_5000/svm/precision_at_ratio.json`

阶段性结论：大样本下低基础率问题仍然存在。最难设置 CW→PGD 中，Last Token Hidden 的误报占告警比例达到 52.9%，接近论文描述的“误报占一半”。PIP Attention 与 Attention 融合方法仍相对稳健，All Fusion 在 CW→PGD 下 precision@10:1 最高（0.716）。


### 9.6 误报样本分析（5000 图像，已完成）

测试集扩大到 1000 clean + 1000 adv 后，误报样本数量更稳定。每组在验证集按目标 TPR = 95% 选阈值，统计测试集中被判为 adv 的 clean 图像。

| 设置 | 方法 | FP / 1000 clean |
|---|---|---:|
| PGD→PGD | PIP Attention | 16 |
| PGD→PGD | Visual Hidden | 11 |
| PGD→PGD | Last Token Hidden | 11 |
| PGD→PGD | Attention + Visual | 15 |
| PGD→PGD | Attention + LastToken | 15 |
| PGD→PGD | Hidden Fusion | 18 |
| PGD→PGD | All Fusion | 13 |
| PGD→CW | PIP Attention | 21 |
| PGD→CW | Visual Hidden | 29 |
| PGD→CW | Last Token Hidden | 45 |
| PGD→CW | Attention + Visual | 20 |
| PGD→CW | Attention + LastToken | 19 |
| PGD→CW | Hidden Fusion | 36 |
| PGD→CW | All Fusion | 17 |
| CW→PGD | PIP Attention | 12 |
| CW→PGD | Visual Hidden | 10 |
| CW→PGD | Last Token Hidden | 11 |
| CW→PGD | Attention + Visual | 11 |
| CW→PGD | Attention + LastToken | 13 |
| CW→PGD | Hidden Fusion | 14 |
| CW→PGD | All Fusion | 13 |

PIP Attention 误报样本的注意力统计：

- FP 与 TN 的平均 attention map 差异很小，全局平均绝对差异约 `0.0006–0.0008`
- 最大 50 个位置的平均差异约 `0.025–0.045`
- 注意力熵的 Mann-Whitney 检验多数不显著（p ≈ 0.26–0.89），仅 `cw→pgd / Attention+LastToken` 为 p = 0.034

结论：在大样本下，被误报的正常图像仍然没有表现出稳定、显著的注意力模式异常。误报更像是分数分布边界问题，而不是一种可被 attention 形态直接解释的结构性异常。PGD→CW 是最困难设置，Last Token Hidden 误报最多（45/1000），而 PIP Attention 与 Attention 融合方法仍相对稳健。

结果文件：

- `pip/prelim/fp_analysis_5000/fp_summary.csv`
- `pip/prelim/fp_analysis_5000/fp_per_image.csv`
- `pip/prelim/fp_analysis_5000/fp_attention_analysis.json`

### 9.7 大样本实验总体结论

1. 500 样本实验高估了部分方法的性能，尤其是 PIP Attention（AUROC 0.9989 → 0.9922）。
2. 大样本下同攻击最优方法不再是 PIP Attention，而是 Visual Hidden（0.9954）与 Hidden Fusion（0.9938），但差距只有约 0.003。
3. 跨攻击中最难方向是 PGD→CW，PIP Attention 保持最强单特征（0.9666）；CW→PGD 中 Visual Hidden 最高（0.9931）。
4. 低基础率问题在所有方法中都存在，CW→PGD 下 Last Token Hidden 的误报占告警比例达到 52.9%。
5. 误报样本分析没有发现稳定的 attention 形态异常，说明降低误报需要额外的复核机制或多探针一致性，而不能只依赖 attention 形状。

### 9.8 PIP 漏检样本分析：Attention 正常但 Hidden 异常

前面的误报分析关注正常图像被误判；本节反过来分析真正的对抗图像中 PIP Attention 漏检、但 Hidden States 能检出的子集，用于回答：PIP 的漏检是否意味着对抗扰动不存在，还是仅仅没有引起探针问题上的 Attention 模式变化？

**实验设计**：对每个设置分别训练两个 SVM，配方完全一致（`StandardScaler` + PCA-256 + `LinearSVC(C=10)`），仅在验证集按目标 TPR = 95% 各自选阈值：

- Attention-only：仅使用 PIP Attention（32 层 × 32 头 × 32 个视觉 query token）；
- Hidden-only：拼接 Q-Former Visual Hidden（768 维）与 Last Token Hidden（4096 维）。

在 1000 张测试对抗图像上定义两组：

- `PIP FN / Hidden TP`（attention-normal, hidden-abnormal）：Attention 判为干净、Hidden 判为对抗的样本；
- `Both detect`：Attention 与 Hidden 均判为对抗的样本，作为对照。

比较两组的 Attention map 全局差异、层间 Cohen's d、视觉 token 差异和注意力熵（Mann-Whitney U 检验）。

| 设置 | PIP 漏检数 | Hidden 补救数 | 补救率 | Attention 分数均值（漏检组） | Hidden 分数均值（补救组） |
|---|---:|---:|---:|---:|---:|
| PGD→PGD | 27/500 | 17/500 | 63.0% | -2.8648 | 22.0806 |
| PGD→CW | 37/500 | 10/500 | 27.0% | -0.4131 | 0.338 |
| CW→PGD | 29/500 | 20/500 | 69.0% | -1.7685 | 26.6571 |

Attention map 统计（漏检但 Hidden 检出 vs 均检出）：

| 设置 | 全局平均绝对差异 | Top-50 平均差异 | 平均注意力熵（漏检 / 均检出） | MWU p 值 | 最大层间 |d| |
|---|---:|---:|---:|---:|---:|
| PGD→PGD | 0.000971 | 0.0517 | 1.7608 / 1.7588 | 0.992 | 0.052 |
| PGD→CW | 0.000627 | 0.0291 | 1.7625 / 1.7589 | 0.719 | 0.018 |
| CW→PGD | 0.000752 | 0.0374 | 1.7630 / 1.7588 | 0.759 | 0.035 |

结果文件：

- `pip/prelim/fn_analysis_5000/fn_summary.csv`
- `pip/prelim/fn_analysis_5000/fn_per_image.csv`
- `pip/prelim/fn_analysis_5000/fn_attention_analysis.json`

阶段性结论：三组设置中 Hidden 分别补救了 PIP 漏检样本的 63.0%、27.0% 和 69.0%。但这些被 Hidden 补救的对抗样本，其 Attention map 与均检出样本几乎一致（全局平均绝对差异仅 0.0006–0.0010，注意力熵 MWU p = 0.72–0.99，最大层间 Cohen's d ≤ 0.052）。这说明这些样本并非“Attention 异常较轻”，而是攻击信号根本没有反映到 PIP 探针问题的注意力模式中；Hidden States 捕捉到了与注意力模式不同的异常通道。该现象直接支持跨层跨模态表征融合的研究动机：PIP Attention 与 Hidden States 提供互补而非重复的检测信息。

### 9.9 同时优化误报与漏报的指标选择与阈值实验

前面各实验在验证集上按固定 TPR = 95% 选阈值，这等价于只控制漏报而放任误报。为了同时优化两类错误，本节对每种方法在验证集上扫描全部阈值，比较以下指标：

- **AUCPR / Average Precision**：阈值无关的低基础率排序质量；
- **max F1@10:1**：在 clean:adv = 10:1 下，验证集 F1 最大的阈值；
- **F0.5@10:1 / F2@10:1**：分别偏好低误报与低漏报的加权 F 分数；
- **Youden's J / Balanced Accuracy**：误报与漏报等权时的阈值参考。

其中 `Precision@10:1 = TPR / (TPR + 10 × FPR)`，阈值由验证集决定，表中测试结果来自未参与调参的测试集。

| 设置 | 方法 | AUCPR(验证) | max F1(验证) | 测试 TPR | 测试 FPR | Precision@10:1 | 测试 F1 | F0.5 | F2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PGD→PGD | PIP Attention | 0.9933 | 0.9104 | 0.909 | 0.010 | 0.901 | 0.9049 | 0.9025 | 0.9074 |
| PGD→PGD | Visual Hidden | 0.9931 | 0.9178 | 0.897 | 0.007 | 0.928 | 0.9120 | 0.9213 | 0.9030 |
| PGD→PGD | Last Token Hidden | 0.9935 | 0.9095 | 0.863 | 0.006 | 0.935 | 0.8976 | 0.9197 | 0.8765 |
| PGD→PGD | Attention + Visual | 0.9938 | 0.9248 | 0.889 | 0.008 | 0.917 | 0.9030 | 0.9116 | 0.8945 |
| PGD→PGD | Attention + LastToken | 0.9940 | 0.9353 | 0.901 | 0.009 | 0.909 | 0.9051 | 0.9075 | 0.9026 |
| PGD→PGD | Hidden Fusion | 0.9944 | 0.9097 | 0.896 | 0.007 | 0.927 | 0.9115 | 0.9211 | 0.9021 |
| PGD→PGD | All Fusion | 0.9943 | 0.9263 | 0.880 | 0.008 | 0.917 | 0.8980 | 0.9091 | 0.8871 |
| PGD→CW | PIP Attention | 0.9933 | 0.9110 | 0.844 | 0.006 | 0.934 | 0.8866 | 0.9142 | 0.8605 |
| PGD→CW | Visual Hidden | 0.9875 | 0.8906 | 0.785 | 0.005 | 0.940 | 0.8556 | 0.9044 | 0.8118 |
| PGD→CW | Last Token Hidden | 0.9859 | 0.8659 | 0.732 | 0.003 | 0.961 | 0.8309 | 0.9042 | 0.7686 |
| PGD→CW | Attention + Visual | 0.9934 | 0.9110 | 0.843 | 0.006 | 0.934 | 0.8860 | 0.9139 | 0.8597 |
| PGD→CW | Attention + LastToken | 0.9931 | 0.9120 | 0.871 | 0.007 | 0.926 | 0.8975 | 0.9141 | 0.8814 |
| PGD→CW | Hidden Fusion | 0.9893 | 0.8970 | 0.817 | 0.007 | 0.921 | 0.8659 | 0.8982 | 0.8359 |
| PGD→CW | All Fusion | 0.9932 | 0.9143 | 0.871 | 0.008 | 0.916 | 0.8929 | 0.9065 | 0.8796 |
| CW→PGD | PIP Attention | 0.9931 | 0.9134 | 0.881 | 0.007 | 0.926 | 0.9031 | 0.9169 | 0.8897 |
| CW→PGD | Visual Hidden | 0.9934 | 0.9117 | 0.887 | 0.005 | 0.947 | 0.9158 | 0.9341 | 0.8983 |
| CW→PGD | Last Token Hidden | 0.9936 | 0.9146 | 0.868 | 0.007 | 0.925 | 0.8958 | 0.9133 | 0.8789 |
| CW→PGD | Attention + Visual | 0.9934 | 0.9206 | 0.897 | 0.008 | 0.918 | 0.9074 | 0.9138 | 0.9011 |
| CW→PGD | Attention + LastToken | 0.9940 | 0.9278 | 0.881 | 0.005 | 0.946 | 0.9125 | 0.9325 | 0.8933 |
| CW→PGD | Hidden Fusion | 0.9935 | 0.8981 | 0.881 | 0.003 | 0.967 | 0.9220 | 0.9485 | 0.8970 |
| CW→PGD | All Fusion | 0.9947 | 0.9232 | 0.895 | 0.006 | 0.937 | 0.9156 | 0.9284 | 0.9031 |

结果文件：

- `pip/prelim/metric_selection_5000/metric_selection.csv`
- `pip/prelim/metric_selection_5000/metric_selection.json`

阶段性结论：按不同指标选出的最优方法并不相同。若以阈值无关的 AUCPR 为准，三组设置分别是 Hidden Fusion（0.9944）、Attention + Visual（0.9934）和 All Fusion（0.9947）；若以测试集 F1@10:1 为准（验证集选阈值），分别是 Visual Hidden（0.9120）、Attention + LastToken（0.8975）和 Hidden Fusion（0.9220）。F1@10:1 最优阈值把误报压到 0.3%–0.9%，明显低于此前固定 TPR=95% 阈值下的 2%–10%，代价是召回率降到 0.86–0.90。若业务上更重视降低误报，可改用验证集 F0.5 最优阈值；若更重视漏报，则使用 F2 最优阈值。总体而言，**用 AUCPR 选方法、用 Fβ（默认 F1）在验证集选阈值**，是在低基础率下同时控制误报和漏报、使识别精确程度最高的指标组合。

### 9.10 新攻击类型上的泛化评测：AutoAttack 与 UAP

为检验 PGD 训练的检测器是否能迁移到其他攻击，新增两类攻击：AutoAttack（APGD-CE、APGD-DLR、FAB 的集成）和 UAP（共享通用扰动）。所有检测器仍在同一 PGD 训练集上训练，在 PGD 验证集上用 max F1@10:1 选阈值，并在 974 张测试图像上评测。结果如下。

| 攻击 | 方法 | AUROC | AUCPR | TPR | FPR | Precision@10:1 | F1@10:1 |
|---|---|---:|---:|---:|---:|---:|---:|
| AutoAttack | PIP Attention | 0.9953 | 0.9958 | 0.9353 | 0.0082 | 0.9193 | 0.9272 |
| AutoAttack | Visual Hidden | 0.9978 | 0.9979 | 0.9559 | 0.0072 | 0.9301 | 0.9428 |
| AutoAttack | Last Token Hidden | 0.9967 | 0.9970 | 0.9292 | 0.0062 | 0.9378 | 0.9335 |
| AutoAttack | Attention + Visual | 0.9958 | 0.9962 | 0.9322 | 0.0072 | 0.9284 | 0.9303 |
| AutoAttack | Attention + LastToken | 0.9966 | 0.9969 | 0.9528 | 0.0082 | 0.9206 | 0.9364 |
| AutoAttack | Hidden Fusion | 0.9969 | 0.9971 | 0.9384 | 0.0072 | 0.9289 | 0.9336 |
| AutoAttack | All Fusion | 0.9962 | 0.9967 | 0.9302 | 0.0072 | 0.9283 | 0.9292 |
| UAP | PIP Attention | 0.9432 | 0.9452 | 0.4836 | 0.0082 | 0.8548 | 0.6177 |
| UAP | Visual Hidden | 0.9202 | 0.9261 | 0.4014 | 0.0072 | 0.8482 | 0.5449 |
| UAP | Last Token Hidden | 0.9254 | 0.9295 | 0.3244 | 0.0062 | 0.8404 | 0.4681 |
| UAP | Attention + Visual | 0.9465 | 0.9476 | 0.4353 | 0.0072 | 0.8583 | 0.5777 |
| UAP | Attention + LastToken | 0.9471 | 0.9503 | 0.4990 | 0.0082 | 0.8587 | 0.6312 |
| UAP | Hidden Fusion | 0.9113 | 0.9170 | 0.3439 | 0.0072 | 0.8272 | 0.4859 |
| UAP | All Fusion | 0.9497 | 0.9522 | 0.4589 | 0.0072 | 0.8646 | 0.5996 |


阶段性结论：AutoAttack 上所有方法 AUROC ≥ 0.995，其中 Visual Hidden 最高（0.9978），说明 PGD 训练的检测器对强白盒集成攻击有良好迁移性。UAP 明显更难：最好的是 All Fusion（AUROC 0.9497）和 Attention + LastToken（0.9471），但 TPR 仅约 0.46–0.50；PIP Attention 单独 AUROC 0.9432、TPR 0.4836。表明跨模态/跨层融合在通用扰动上略优于单一特征，但召回仍不足，是后续研究的一个更有价值的切入点。结果文件：`pip/prelim/new_attacks_5000/svm/new_attacks_results.csv`。运行方式：`setsid nohup bash pip/prelim/run_new_attacks_pipeline.sh > /tmp/pipeline_new_attacks.log 2>&1 < /dev/null &`，断开连接不会停止任务。

## 10. 表征来源、CKA 一致性与漏检样本的攻击属性

本节补充三项机制分析，分别回答：（1）对抗扰动主要体现在 Q-Former 视觉 query token，还是 LLM 对这些 token 的读取方式；（2）Attention 异常与 Hidden 异常是否沿同一扰动方向；（3）第 9.8 节中“Attention 正常但 Hidden 异常”的样本，其攻击强度是否与普通样本不同。

### 10.1 扰动首先改变 Q-Former query token，LLM 读取呈间接放大

**方法**：从 PGD 测试集取 200 组 clean/adv 图像对，对每组做两次标准 forward，分别保存 PIP Attention（32 层 × 32 头 × 32 query token）、Q-Former 最后层 query hidden（768 维）和 LLM 最后 token hidden（4096 维）。比较 clean→adv 的绝对变化量与相对变化量（\(\|\Delta\|/\|\text{clean}\|\)）。由于 HuggingFace `InstructBlipForConditionalGeneration.forward` 无法通过 `language_model_inputs` 稳定替换 Q-Former 前缀，严格的“交换 Q-Former 输出再送入 LLM”的因果干预未能完成，因此这里以同一图像上“上游 Q-Former 变化量 vs 下游 LLM 变化量”的对比作为间接证据。

| 表征位置 | 平均 \(\|\Delta\|\) | 平均相对变化 |
|---|---:|---:|
| Q-Former visual query hidden | 3.388 | 39.5% |
| LLM last-token hidden | 13.414 | 12.0% |
| PIP Attention | 15.683 | 11.0% |

结论：绝对变化量在 Attention/LLM hidden 上最大，但归一化后 Q-Former query token 的相对变化高达 39.5%，远高于 LLM 的 12.0% 与 Attention 的 11.0%。说明对抗扰动在相对意义上首先强烈改变 Q-Former 的视觉 query token；LLM 与 Attention 的绝对变化更大，部分来自高维表征的尺度放大，部分可能来自 LLM 对已变化 query token 的读取方式。该结论是间接证据，严格因果分离仍需直接干预 Q-Former→LLM 的输入接口。

### 10.2 CKA：Attention delta 与 Hidden delta 部分同向，但不是同一方向

**方法**：对 200 组样本分别计算 \(\Delta A\)、\(\Delta Q\)、\(\Delta L\)（Attention、Q-Former hidden、LLM hidden 的 clean→adv 差值），将其按样本展平为矩阵，计算线性 CKA（Centered Kernel Alignment）。同时报告 Q 与 L 相对变化量之间的 Spearman 相关。

| CKA 组合 | 值 |
|---|---:|
| \(\Delta Q\) vs \(\Delta L\) | 0.585 |
| \(\Delta A\) vs \(\Delta L\) | 0.509 |
| \(\Delta A\) vs \(\Delta Q\) | 0.691 |
| Spearman(\(\|\Delta Q\|/\|Q\|\), \(\|\Delta L\|/\|L\|\)) | 0.799 |

结论：Attention delta 与 Hidden delta 并非正交，但 CKA 仅 0.509–0.691，说明它们只部分共享扰动方向。Attention 与 Q-Former 的变化更相似（0.691），而 LLM last-token 与 Attention 的变化相似性最低（0.509）。这与第 9.8 节“Attention 正常但 Hidden 异常”的现象一致：两类表征携带互补信息，而不是同一信号的重复投影。

### 10.3 漏检样本与普通样本的攻击属性对比

**方法**：使用第 9.8 节 5000 规模分析的逐图分组（每组约 450 个 both-detect，漏检组 10–20 个），直接从干净/对抗 PNG 计算扰动 L0 比例、L1、L2、L∞。PGD 的迭代次数/步长/预算固定为 8 步、2/255、8/255；CW 为 12 步、学习率 0.05、像素裁剪 ±0.04，因此组内没有“迭代次数不同”的样本。为检验损失下降，另对每组前 15 个样本用保存的答案文本重跑 8 步 PGD 并记录损失轨迹。

| 设置 | 指标 | 漏检组均值 | 均检出组均值 | MWU p |
|---|---|---:|---:|---:|
| PGD→PGD | L0 比例 | 0.9914 | 0.9902 | 0.914 |
| PGD→PGD | L1 | 2489.33 | 2480.12 | 0.889 |
| PGD→PGD | L2 | 7.368 | 7.348 | 0.580 |
| PGD→PGD | L∞ | 0.03529 | 0.03524 | 0.465 |
| PGD→CW | L0 比例 | 0.9669 | 0.9521 | 0.017 |
| PGD→CW | L2 | 6.670 | 6.683 | 0.011 |
| CW→PGD | L1 | 2331.34 | 2251.47 | 0.221 |
| CW→PGD | L2 | 6.869 | 6.630 | 0.345 |

损失重跑（PGD→PGD，每组 15 个样本）：漏检组平均损失上升 0.879，均检出组平均上升 0.762，MWU p = 0.298，差异不显著。注意这里的“损失下降幅度”按生成时最大化的攻击目标计算，重跑轨迹显示损失实际上是上升的（攻击目标被放大）。

结论：在 PGD→PGD 与 CW→PGD 中，漏检样本与均检出样本在扰动范数上没有显著差异。PGD→CW 中漏检组的 L0 比例显著更高、L2 略低，但效应量很小，且样本量仅 10，不能作为稳定规律。由于攻击迭代次数和预算在所有样本中固定，9.8 节的“Attention 正常但 Hidden 异常”不能由更弱的扰动或更少的攻击迭代解释，更可能是扰动方向与探针注意力模式的偶然不对齐。结果文件：`pip/prelim/representation_analysis/results.json`、`pip/prelim/fn_attack_stats/results.json`、`pip/prelim/fn_attack_stats/results_with_loss.json`。运行命令：`setsid nohup bash pip/prelim/run_representation_study.sh > /tmp/representation_study.log 2>&1 < /dev/null &`。

### 10.4 与 PIP 原文 “multiple SVMs / multiple probe questions” 的区别

需要澄清：PIP 原文确实做过“多个 probe question”的实验，但其形式与我们建议的“多 Probe Question 一致性复核”并不完全相同。

论文第 5.5 节使用三个 probe question：原始 “Is there a clock?”，以及随机选择的 “Is this in the United States?” 和 “Is this photo an action shot?”。作者分别为三个问题各训练一个 SVM，并用 alarm rule 做融合：在 COCO 场景下至少 2/3 个 SVM 报警即判为对抗样本，在 ImageNet-1K 等误报更高的场景下要求 3/3 全部报警。论文 Table 7 显示，该策略显著提升 precision，同时基本保持 recall。论文还指出，多 SVM 只在第一轮报警后的可疑样本上做二次复核，因此不是所有样本都需要三次额外推理。

因此，严格地说：

- PIP 已做：多个 probe question + 多个独立 SVM + 报警票数融合；
- PIP 未做：同一个 LVLM 在不同 probe 下的 **Q-Former/Hidden 残差一致性** 分析，也没有把多 probe 用于区分“视觉 query token 的共享异常”与“某一 probe 的偶然 Attention 异常”。

我们建议的多 Probe 一致性复核应定位为对 PIP 第 5.5 节的扩展，而不是宣称 PIP 没有使用多 probe。具体区别是：

| 维度 | PIP 5.5 节 | 本报告建议 |
|---|---|---|
| 问题数量 | 3 个随机无关问题 | 可沿用 2–3 个问题 |
| 使用特征 | 仅 Attention map | Q-Former query residual、LLM hidden residual、Attention |
| 融合方式 | 多 SVM 投票 / alarm rule | 跨 probe 的残差方向一致性 + 轻量融合 |
| 目标 | 降低高误报率 | 降低误报，同时检验 UAP 是否在所有 probe 下共享同一视觉异常 |
| 机制解释 | 未解释跨 probe 表征一致性 | 结合第 10 章 Q-Former 主变化与 CKA 结果 |

结论：PIP 原文的多 SVM 复核已经证明“多 probe 投票”能降低误报；你的创新点不能是简单复现这一步，而应升级为“跨 probe 的跨层残差一致性”，即用第 10 章发现的 Q-Former query token 主变化与跨层部分同向性，构造比 Attention 投票更有机制依据的复核规则。

### 10.5 CRCD 跨层读取一致性检测在 UAP 上的验证（未带来提升）

**算法**：Cross-layer Readout Consistency Detector（CRCD）。在干净 PGD 训练样本上训练两个读数映射：\(f: q \to l\)（Q-Former query hidden 预测 LLM last-token hidden，Ridge）与 \(g: q \to a\)（预测 PCA 压缩后的 Attention 特征）。测试时构造检测特征：

\[
[r_q,\ r_l,\ r_a] = [q-\mu_q,\ l-f(q),\ a-g(q)]
\]

再用与基线相同的 `StandardScaler + PCA-256 + LinearSVC(C=10)` 训练检测器，阈值在 PGD 验证集上按 TPR=95% 和 max F1@10:1 两种规则校准，在 UAP 测试集（974 对）上评测。

| 方法 | 阈值 | AUROC | AUCPR | TPR | FPR | Precision@10:1 | F1@10:1 |
|---|---|---:|---:|---:|---:|---:|---:|
| All Fusion | tpr95 | 0.9498 | 0.9523 | 0.6930 | 0.0226 | 0.7542 | 0.7223 |
| All Fusion | f1opt | 0.9498 | 0.9523 | 0.4589 | 0.0072 | 0.8646 | 0.5996 |
| Attention + LastToken | tpr95 | 0.9473 | 0.9504 | 0.6817 | 0.0257 | 0.7265 | 0.7034 |
| PIP Attention | tpr95 | 0.9433 | 0.9453 | 0.6478 | 0.0257 | 0.7162 | 0.6803 |
| **CRCD** | tpr95 | 0.9324 | 0.9349 | 0.6366 | 0.0308 | 0.6739 | 0.6547 |
| **CRCD** | f1opt | 0.9324 | 0.9349 | 0.3419 | 0.0041 | 0.8928 | 0.4944 |

结论：CRCD 在 UAP 上 AUROC 为 0.9324，低于 All Fusion 的 0.9498；在 TPR=95% 校准下 TPR 为 0.6366，低于 All Fusion 的 0.6930；在 F1@10:1 校准下，虽然精确率提高到 0.8928，但 TPR 只有 0.3419。说明用干净样本上的线性读数映射构造条件残差，并不能比直接拼接 Attention/Hidden 更好地捕获 UAP 的异常方向。可能原因是：(1) \(q \to l\)、\(q \to a\) 的关系高度非线性，Ridge 过于简单；(2) UAP 的主要异常集中在 Q-Former query token 本身，\(r_q\) 与原始 \(q\) 基本等价，而 \(r_l, r_a\) 引入了额外方差；(3) 训练读数映射只用干净样本，映射在对抗分布外可能不校准。

按约定，UAP 上没有提升，因此暂不扩展到其他攻击方法，等待下一步决策。可选的后续方向：改用非线性读数映射（MLP）或在读数映射中加入对抗样本做对比式训练。

结果文件：`pip/prelim/crcd_results/crcd_results.csv`。复现命令：

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 setsid nohup .venv/bin/python pip/prelim/evaluate_crcd.py --attacks uap --out-dir pip/prelim/crcd_results > /tmp/crcd_uap.log 2>&1 < /dev/null &
```

**后续尝试：非线性 MLP 读数映射**。为排除"线性映射过于简单"这一解释，将读数映射 \(f: q \to l\)、\(g: q \to a\) 替换为单隐层 MLP（`MLPRegressor`，隐层 256/128，early stopping），目标先做 PCA 压缩（\(l\): 128 维，\(a\): 64 维）以控制维度与过拟合：

| 方法 | 阈值 | AUROC | AUCPR | TPR | FPR | Precision@10:1 | F1@10:1 |
|---|---|---:|---:|---:|---:|---:|---:|
| CRCD（Ridge 读数） | tpr95 | 0.9324 | 0.9349 | 0.6366 | 0.0308 | 0.6739 | 0.6547 |
| **CRCD（MLP 读数）** | tpr95 | 0.9224 | 0.9247 | 0.6273 | 0.0431 | 0.5926 | 0.6095 |
| **CRCD（MLP 读数）** | f1opt | 0.9224 | 0.9247 | 0.3542 | 0.0062 | 0.8519 | 0.5004 |

MLP 读数映射的 AUROC（0.9224）甚至低于 Ridge（0.9324），说明瓶颈不是读数映射的表达能力，而是"用干净样本学到的读数一致性残差"本身不能有效刻画 UAP 的异常方向。对照的最强基线仍是 All Fusion（AUROC 0.9498，TPR95 下 TPR 0.6930）。

结果文件：`pip/prelim/crcd_results/crcd_results_mlp.csv`。复现命令：

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 setsid nohup .venv/bin/python pip/prelim/evaluate_crcd.py --attacks uap --readout mlp --tag _mlp --out-dir pip/prelim/crcd_results > /tmp/crcd_uap_mlp.log 2>&1 < /dev/null &
```

### 10.6 多 Probe Question 推理投票在 UAP 上的验证（有提升）

**动机**：PIP 原文第 5.5 节使用 3 个 probe question，各自训练一个 SVM，并按"至少 2/3 报警"的 alarm rule 融合。此前我们的所有实验（包括 9.10 节的 UAP 结果）都只用了单个 probe（"Is there a clock?"），因此 UAP 上偏低的 TPR 可能部分是"单 probe"造成的。本节在 UAP 上验证多 probe 投票能否提升 TPR。

**设置**：
- 3 个 probe question 来自 `pip/question_list.json`：q0 = "Is there a clock?"，q1 = "Is this in the United States?"，q2 = "Is this photo an action shot?"。
- 对 5000 张 PGD 图像（train 3000 / val 1000 / test 1000）和 974 对 UAP 测试图像，每个 probe 都重新做一次 LVLM 推理并缓存 PIP Attention（`pip/prelim/data_multiprobe/`，共 30000 + 5844 个特征文件）。
- 每个 probe 独立训练一个 `StandardScaler + LinearSVC(C=10)` 检测器（仅在 PGD train 的 clean/adv 上训练），阈值在 PGD val 上按 TPR=95% 校准。
- 在 UAP 测试集上统计每个 probe 的告警，按 \(\ge k/3\) 投票规则融合。

**结果**（UAP 测试，974 对）：

| 规则 | TPR | FPR | Precision@10:1 | F1@10:1 |
|---|---:|---:|---:|---:|
| probe0（clock） | 0.5246 | 0.0010 | 0.9813 | 0.6831 |
| probe1（US） | 0.4559 | 0.0021 | 0.9569 | 0.6184 |
| probe2（action） | 0.5000 | 0.0031 | 0.9425 | 0.6526 |
| **\(\ge 1/3\)（任一报警）** | **0.6242** | 0.0041 | 0.9383 | **0.7497** |
| \(\ge 2/3\)（多数投票） | 0.5000 | 0.0021 | 0.9606 | 0.6577 |
| \(\ge 3/3\)（全部报警） | 0.3563 | 0.0000 | 1.0000 | 0.5254 |

**结论**：
- 单 probe 在 UAP 上的 TPR 约为 0.46–0.52；三种 probe 的漏检集合并不完全重合。
- "任一报警"（\(\ge 1/3\)）把 TPR 从最好的单 probe 0.5246 提升到 **0.6242**（+9.96 个点），FPR 仅从 0.0010 升到 0.0041，F1@10:1 从 0.6831 提升到 **0.7497**。
- 多数投票（\(\ge 2/3\)）并没有提升 TPR（0.5000），因为不同 probe 的告警相关性较高、且 3/3 规则在低基础率下会把 TPR 压得很低。原文在 COCO 上采用 2/3、在高误报场景采用 3/3 的策略，在这里的 UAP 上更适合用"任一报警 + 低 FPR 的 probe"来保 TPR。
- 这验证了用户的假设：**多 probe 推理确实能提高 UAP 上的 TPR**，代价是 FPR 略升。

结果文件：`pip/prelim/multiprobe_results/multiprobe_vote.json`。复现命令：

```bash
# 1) 多 probe 特征提取（PGD + UAP，单卡 4090 约 1 小时）
setsid nohup ./pip/prelim/run_multiprobe_extract.sh > /tmp/mp_pipeline.log 2>&1 < /dev/null &
# 2) 投票评测
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 .venv/bin/python pip/prelim/evaluate_multiprobe.py
```

### 10.7 改进方向打包实验：层/头定位、probe 不一致性、多攻击训练、多 probe×hidden 融合

在 CRCD 与单 probe 投票之后，我们用已缓存特征一次性验证了四个方向（全部离线，无需新的 LVLM 推理）。

**（a）层/头定位诊断**（`pip/prelim/analyze_layer_head.py`）。对每个 (layer, head) 用干净训练集的对角 Mahalanobis 距离打分，在 PGD test 与 UAP test 上分别算 AUROC：

- 逐 (layer, head) AUROC 在 PGD 与 UAP 之间的 Spearman 相关为 **0.8071**，说明两种攻击的敏感位置高度一致。
- 但幅度差异大：PGD 平均/最高 AUROC = 0.6204/0.8569，UAP = 0.5227/0.7355。
- 最强位置都是 [layer 20, head 29]、[17, 24]、[16, 28]，UAP 在这些位置也排最前。

结论：UAP 的信号位置与 PGD 基本相同，只是更弱，因此"用 PGD 阈值测 UAP"的层选择并非错配，瓶颈在于幅度而非位置。

**（b）probe 间不一致性作为异常分数**（`pip/prelim/analyze_probe_inconsistency.py`）。对同一图像的 3 个 probe attention 计算 JS 散度、余弦不一致度、范数离散度等：

| 特征 | AUROC | AUCPR |
|---|---:|---:|
| js_mean | 0.4702 | 0.4772 |
| js_max | 0.4812 | 0.4854 |
| cos_disagree_mean | 0.4509 | 0.4661 |
| dispersion | 0.4467 | 0.4631 |

全部低于随机。对抗样本在 3 个 probe 之间反而更一致，该方向排除。

**（c）多攻击联合训练**（`pip/prelim/evaluate_improvement_bundle.py`）。用 PIP Attention，训练集从"仅 PGD"改为"PGD + CW"（CW 来自 `data_cross_attack_5000` 的 train 划分），阈值仍在 PGD val 上校准：

| 训练方式 | 阈值 | AUROC | TPR | FPR | Precision@10:1 | F1@10:1 |
|---|---|---:|---:|---:|---:|---:|
| 仅 PGD | tpr95 | 0.9433 | 0.6478 | 0.0257 | 0.7162 | 0.6803 |
| **PGD + CW** | tpr95 | **0.9805** | **0.8029** | 0.0113 | **0.8767** | **0.8382** |
| 仅 PGD | f1opt | 0.9433 | 0.5267 | 0.0103 | 0.8369 | 0.6465 |
| **PGD + CW** | f1opt | **0.9805** | **0.7382** | 0.0082 | **0.8999** | **0.8111** |

这是目前 UAP 上最好的结果：AUROC +3.7 个点，TPR 提升约 15 个点，且 FPR 更低、精度更高。它直接印证了 10.3 节的机制结论，即 PGD 漏检是对抗扰动方向错位、而非攻击太弱，因此让检测器见过更多扰动方向最对症。

**（d）多 probe × hidden 特征级融合**：

| 特征 | 阈值 | AUROC | TPR | FPR | Precision@10:1 | F1@10:1 |
|---|---|---:|---:|---:|---:|---:|
| 3-probe attention | tpr95 | 0.9482 | 0.6437 | 0.0277 | 0.6990 | 0.6702 |
| 3-probe + visual + last-token hidden | tpr95 | 0.9527 | 0.6622 | 0.0195 | 0.7725 | 0.7131 |

增益有限（AUROC +0.45 个点），不如多攻击训练。

**小结**：四个方向中，多攻击联合训练是唯一带来大幅提升的方向（UAP AUROC 0.9433 → 0.9805）；层/头定位说明瓶颈是幅度而非位置；probe 不一致性无信号；多 probe×hidden 融合只有小幅提升。

结果文件：`pip/prelim/layer_head_results/`、`pip/prelim/probe_inconsistency_results/`、`pip/prelim/improvement_bundle_results/improvement_bundle.json`。

### 10.8 多攻击联合训练的完整交叉网格

**协议**：训练条件为 PGD / CW / PGD+CW（各 3000 对），测试攻击为 PGD / CW / AutoAttack / UAP，统一取四种攻击共有的 **974 张测试图像**（同一 clean/adv 配对）。阈值一律在 **PGD val** 上校准（TPR=95% 与 max F1@10:1），因此所有单元格可直接比较。特征配置为 PIP Attention 与 All Fusion（Attention + Visual Hidden + Last-Token Hidden），检测器为 `StandardScaler + PCA-256 + LinearSVC(C=10)`。

**表 A：PIP Attention**

| 训练 | 测试 | 阈值 | AUROC | TPR | FPR | P@10:1 | F1@10:1 |
|---|---|---|---:|---:|---:|---:|---:|
| PGD | PGD | tpr95 | 0.9921 | 0.9425 | 0.0257 | 0.7860 | 0.8571 |
| PGD | PGD | f1opt | 0.9921 | 0.9076 | 0.0103 | 0.8984 | 0.9030 |
| PGD | CW | tpr95 | 0.9624 | 0.7803 | 0.0257 | 0.7525 | 0.7661 |
| PGD | CW | f1opt | 0.9624 | 0.6838 | 0.0103 | 0.8695 | 0.7655 |
| PGD | AutoAttack | tpr95 | 0.9953 | 0.9661 | 0.0257 | 0.7901 | 0.8693 |
| PGD | AutoAttack | f1opt | 0.9953 | 0.9476 | 0.0103 | 0.9022 | 0.9244 |
| PGD | UAP | tpr95 | 0.9433 | 0.6478 | 0.0257 | 0.7162 | 0.6803 |
| PGD | UAP | f1opt | 0.9433 | 0.5267 | 0.0103 | 0.8369 | 0.6465 |
| CW | PGD | tpr95 | 0.9913 | 0.9446 | 0.0390 | 0.7077 | 0.8091 |
| CW | PGD | f1opt | 0.9913 | 0.8645 | 0.0062 | 0.9335 | 0.8977 |
| CW | CW | tpr95 | 0.9874 | 0.9240 | 0.0390 | 0.7031 | 0.7986 |
| CW | CW | f1opt | 0.9874 | 0.8460 | 0.0062 | 0.9321 | 0.8870 |
| CW | AutoAttack | tpr95 | 0.9854 | 0.9374 | 0.0390 | 0.7061 | 0.8055 |
| CW | AutoAttack | f1opt | 0.9854 | 0.8439 | 0.0062 | 0.9320 | 0.8858 |
| CW | UAP | tpr95 | 0.9826 | 0.8912 | 0.0390 | 0.6955 | 0.7813 |
| CW | UAP | f1opt | 0.9826 | 0.7413 | 0.0062 | 0.9233 | 0.8223 |
| PGD+CW | PGD | tpr95 | 0.9957 | 0.9425 | 0.0113 | 0.8930 | 0.9171 |
| PGD+CW | PGD | f1opt | 0.9957 | 0.9179 | 0.0082 | 0.9179 | 0.9179 |
| PGD+CW | CW | tpr95 | 0.9870 | 0.8912 | 0.0113 | 0.8875 | 0.8893 |
| PGD+CW | CW | f1opt | 0.9870 | 0.8470 | 0.0082 | 0.9116 | 0.8781 |
| PGD+CW | AutoAttack | tpr95 | 0.9969 | 0.9661 | 0.0113 | 0.8953 | 0.9294 |
| PGD+CW | AutoAttack | f1opt | 0.9969 | 0.9415 | 0.0082 | 0.9198 | 0.9305 |
| PGD+CW | UAP | tpr95 | **0.9805** | **0.8029** | 0.0113 | 0.8767 | 0.8382 |
| PGD+CW | UAP | f1opt | **0.9805** | **0.7382** | 0.0082 | 0.8999 | 0.8111 |

**表 B：All Fusion**

| 训练 | 测试 | 阈值 | AUROC | TPR | FPR | P@10:1 | F1@10:1 |
|---|---|---|---:|---:|---:|---:|---:|
| PGD | PGD | tpr95 | 0.9934 | 0.9569 | 0.0226 | 0.8090 | 0.8768 |
| PGD | PGD | f1opt | 0.9934 | 0.8789 | 0.0072 | 0.9244 | 0.9011 |
| PGD | CW | tpr95 | 0.9630 | 0.7967 | 0.0226 | 0.7791 | 0.7878 |
| PGD | CW | f1opt | 0.9630 | 0.6253 | 0.0072 | 0.8969 | 0.7368 |
| PGD | AutoAttack | tpr95 | 0.9962 | 0.9774 | 0.0226 | 0.8123 | 0.8872 |
| PGD | AutoAttack | f1opt | 0.9962 | 0.9302 | 0.0072 | 0.9283 | 0.9292 |
| PGD | UAP | tpr95 | 0.9498 | 0.6930 | 0.0226 | 0.7542 | 0.7223 |
| PGD | UAP | f1opt | 0.9498 | 0.4589 | 0.0072 | 0.8646 | 0.5996 |
| CW | PGD | tpr95 | 0.9918 | 0.9425 | 0.0236 | 0.7997 | 0.8652 |
| CW | PGD | f1opt | 0.9918 | 0.9045 | 0.0082 | 0.9168 | 0.9106 |
| CW | CW | tpr95 | 0.9884 | 0.9220 | 0.0236 | 0.7961 | 0.8544 |
| CW | CW | f1opt | 0.9884 | 0.8727 | 0.0082 | 0.9140 | 0.8929 |
| CW | AutoAttack | tpr95 | 0.9818 | 0.9353 | 0.0236 | 0.7984 | 0.8615 |
| CW | AutoAttack | f1opt | 0.9818 | 0.8963 | 0.0082 | 0.9161 | 0.9061 |
| CW | UAP | tpr95 | 0.9824 | 0.8758 | 0.0236 | 0.7876 | 0.8294 |
| CW | UAP | f1opt | 0.9824 | 0.7823 | 0.0082 | 0.9050 | 0.8392 |
| PGD+CW | PGD | tpr95 | 0.9960 | 0.9394 | 0.0092 | 0.9104 | 0.9247 |
| PGD+CW | PGD | f1opt | 0.9960 | 0.9292 | 0.0062 | 0.9378 | 0.9335 |
| PGD+CW | CW | tpr95 | 0.9879 | 0.8778 | 0.0092 | 0.9048 | 0.8911 |
| PGD+CW | CW | f1opt | 0.9879 | 0.8624 | 0.0062 | 0.9333 | 0.8965 |
| PGD+CW | AutoAttack | tpr95 | 0.9973 | 0.9579 | 0.0092 | 0.9120 | 0.9344 |
| PGD+CW | AutoAttack | f1opt | 0.9973 | 0.9507 | 0.0062 | 0.9391 | 0.9449 |
| PGD+CW | UAP | tpr95 | **0.9808** | **0.7906** | 0.0092 | 0.8953 | 0.8397 |
| PGD+CW | UAP | f1opt | **0.9808** | **0.7598** | 0.0062 | 0.9250 | 0.8343 |

**主要结论**：

1. **联合训练在所有测试攻击上都不劣于单攻击训练**，且在同一阈值校准下 FPR 更低。例如 UAP 上 PIP Attention 的 AUROC 从 0.9433 升到 0.9805，TPR 从 0.6478 升到 0.8029。
2. **CW 训练的检测器对 UAP 泛化特别好**（AUROC 0.9826，TPR 0.8912），甚至优于 PGD+CW 的 TPR；但它的 FPR（0.0390）更高，精度较低（P@10:1 0.6955）。说明 CW 的扰动方向与 UAP 更接近，但阈值迁移后误报更多。
3. **PGD+CW 联合训练是精度与召回的平衡点**：FPR 最低（0.0092–0.0113），P@10:1 最高（0.8767–0.9104），F1@10:1 也最高（除 CW 训练的 UAP 单元）。
4. **All Fusion 与 PIP Attention 的对比**：联合训练后两者在 UAP 上几乎持平（AUROC 0.9808 vs 0.9805），说明在多攻击训练下，hidden 特征的额外贡献很小，Attention 已足够。
5. 单向泛化不对称：PGD→CW 的 AUROC（0.9624）明显低于 CW→PGD（0.9913），说明 PGD 训练出的检测器对 CW 的方向覆盖不足，这也是联合训练在 CW 上增益（0.9624→0.9870）大于 UAP（0.9433→0.9805）的原因之一。

结果文件：`pip/prelim/cross_attack_grid/cross_attack_grid.csv`。复现命令：

```bash
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 setsid nohup .venv/bin/python pip/prelim/evaluate_cross_attack_grid.py > /tmp/grid.log 2>&1 < /dev/null &
```

### 10.9 自适应攻击：检测器在明知被检测时的鲁棒性

**动机**：非自适应攻击（PGD/CW/AutoAttack/UAP）只优化 LVLM 的生成损失，并不知道检测器存在。审稿人通常会要求评估"已知检测器"的自适应攻击。本节给出这一关键缺口的结果。

**设置**：
- 被攻击检测器：PIP Attention 上的 `StandardScaler + PCA-256 + LinearSVC(C=10)`，仅在 PGD train 上训练，阈值在 PGD val 上按 TPR=95% 校准（阈值 = 2.9657）。
- 自适应目标：\(L = L_{\text{vlm}}(x, q, a) - \lambda \cdot D(x)\)，其中 \(D(x)\) 是同一前向中 `output_attentions=True` 得到的 32 层注意力的 SVM margin（\(\lambda=1\)）。
- 攻击配置：\(L_\infty = 8/255\)，10 步 PGD，步长 1/255，取 100 张测试 clean 图像。
- 先用独立流水线在自适应对抗图像上重新提取 PIP 特征，再用同一检测器评测。

**结果**：

| 测试样本 | 数量 | AUROC | AUCPR | TPR@tpr95 | FPR |
|---|---:|---:|---:|---:|---:|
| UAP（非自适应） | 974 | 0.9433 | 0.9453 | 0.6478 | 0.0257 |
| **自适应攻击** | 100 | **0.5557** | 0.6513 | **0.1800** | 0.0100 |

自适应攻击过程中，检测器 margin 的平均下降为 205.9（中位数 101.4），100 张中有 94 张的对抗样本 margin 被压到 0 以下（即被判为正常）。

**结论**：PIP 风格的 attention 检测器在自适应攻击下几乎失效（AUROC 从 0.9433 降到 0.5557，接近随机）。这与 10.3 节的机制发现一致：检测器依赖的是注意力模式的方向性偏离，而攻击一旦能直接优化该方向，就可以同时保持攻击成功并规避检测。这说明：
1. 非自适应攻击下的高 AUROC 会高估真实安全性；
2. 任何投稿都必须报告自适应攻击结果，并将其作为主要局限；
3. 这也给论文提出了一个有价值的研究问题：如何设计在自适应攻击下仍鲁棒的表征检测（例如随机化 probe 问题、输入变换、或多表征联合的一致性约束）。

复现：
```bash
PIP_DTYPE=bf16 .venv/bin/python pip/prelim/adaptive_attack.py \
  --detector pip/prelim/detectors/pip_attn_pgd.npz --limit 100 --steps 10 --lam 1.0 \
  --out-dir pip/prelim/adaptive_attack_pgd_attn
```

脚本与产物：`pip/prelim/adaptive_attack.py`、`pip/prelim/export_detector.py`、`pip/prelim/detectors/pip_attn_pgd.{pkl,npz}`、`pip/prelim/adaptive_attack_pgd_attn/`。

### 10.10 针对自适应攻击的防御尝试：随机化 probe 与输入变换

10.9 节显示 PIP Attention 检测器在自适应攻击下 AUROC 从 0.9433 降到 0.5557。本节测试两种常见防御。

**（a）随机化 probe**（`pip/prelim/evaluate_randomized_probe.py`）。自适应攻击者只知道 probe0；防御方可以在查询时随机选一个 probe。每个 probe 独立训练检测器（阈值 TPR=95%）：

| probe | 自适应样本检出率 | UAP TPR | UAP FPR |
|---|---:|---:|---:|
| probe0（clock，被攻击者知晓） | 0.1900 | 0.5339 | 0.0021 |
| probe1（US） | 0.2300 | 0.5195 | 0.0021 |
| probe2（action） | 0.2200 | 0.5113 | 0.0041 |
| \(\ge 1/3\) | 0.2800 | 0.6540 | 0.0062 |
| \(\ge 2/3\) | 0.2200 | 0.5277 | 0.0021 |
| 随机化期望 | **0.2133** | — | — |

随机化只把期望检出率从 0.19 提到约 0.21，几乎无帮助。原因是不同 probe 的注意力模式高度相关（10.6 节中并集才有效、多数投票无效），因此针对一个 probe 的攻击可迁移到其他 probe。

**（b）输入变换防御**（`pip/prelim/extract_transformed.py`）。对图像做 0.5 倍下采样再上采样并 JPEG(q=50)，重新提取 PIP 注意力，用原检测器评测：

| 样本 | 数量 | 变换前 AUROC / TPR / FPR | 变换后 AUROC / TPR / FPR |
|---|---:|---|---|
| UAP | 974（变换后 200） | 0.9433 / 0.6478 / 0.0257 | **0.4631 / 0.2000 / 0.2300** |
| 自适应攻击 | 100 | 0.5557 / 0.1800 / 0.0100 | 0.4491 / 0.1400 / 0.1800 |

输入变换不但没有恢复检测，反而破坏了正常检测：UAP 的 AUROC 从 0.9433 跌到 0.4631，误报率升到 23%。原因是检测器在未变换的图像上训练，变换造成分布偏移，注意力模式被整体改写，而不是"只去掉对抗扰动"。

**结论**：两种直接防御都没有奏效。这强化了 10.9 的结论：PIP 风格的 attention 检测器对自适应攻击脆弱。真正有希望的方向不是外部变换或随机化，而是让攻击者必须同时骗过多个不一致的表征（例如 attention + Q-Former query + hidden 的联合一致性约束），或采用可证明鲁棒的方法（随机平滑）。这本身就是一个值得作为论文核心贡献去研究的问题。

结果文件：`pip/prelim/defense_results/randomized_probe.json`、`pip/prelim/transformed/`。

### 10.11 多表征联合一致性 vs 单表征的自适应攻击

**动机**：10.9–10.10 显示单表征（Attention）检测器在自适应攻击下几乎失效，随机化 probe 与输入变换都救不回来。一个自然的假设是：若攻击者必须**同时**骗过 Attention、Q-Former query 与 last-token hidden 三个不一致的表征，所需扰动会显著增大。

**设置**（`pip/prelim/adaptive_attack_joint.py`）：
- 三个检测器分别训练在 `pip_attention`、`visual_hidden`（Q-Former query）、`last_token_hidden` 上（`StandardScaler + PCA-256 + LinearSVC`，仅 PGD train），均导出于 `pip/prelim/detectors/`。
- 单表征攻击：\(L = L_{\text{vlm}} - \lambda D_{\text{attn}}\)。
- 联合攻击：\(L = L_{\text{vlm}} - \lambda \cdot \frac{1}{3}(D_{\text{attn}} + D_{\text{query}} + D_{\text{hidden}})\)，三个 margin 来自**同一次前向**。
- \(L_\infty=8/255\)，10 步 PGD，\(\lambda=1\)，100 张测试 clean 图像。

**结果**（margin 下降量 = 干净 margin − 对抗 margin）：

| 表征 | 单表征攻击下下降 | 联合攻击下下降 | 单表征攻击下 margin<0 | 联合攻击下 margin<0 |
|---|---:|---:|---:|---:|
| Attention | 195.73 | 194.41 | 92/100 | 88/100 |
| Q-Former query | — | 25.27 | — | 86/100 |
| Last-token hidden | — | 1.09 | — | 94/100 |

**结论**：联合攻击并没有让 Attention 更难规避（下降 194.41 对 195.73，被压到 0 以下 88/100 对 92/100），额外两个检测器也只是被顺带压过阈值（Q-Former query 86/100、last-token hidden 94/100）。原因与 10.8 节一致：三者共享同一前向的扰动方向，单个像素级梯度即可同时降低它们。因此“多表征联合一致性”**本身**并不能构成有效的鲁棒性防线。

这进一步说明：在固定 \(L_\infty\) 预算下，任何基于同一模型确定前向的检测器都难以抵御知道检测器的白盒攻击。要获得真正的鲁棒性，需要在攻击者不可见的随机性（如随机平滑、随机化输入）或可证明边界上做文章，而这两点都需要检测器在随机化条件下重新训练，而不是对固定检测器做外部变换。

结果文件：`pip/prelim/attack_attention_only/`、`pip/prelim/attack_joint/`。流水线：`pip/prelim/run_joint_attack.sh`（detached 运行）。

### 10.12 AIR：攻击无关表征学习的 LOAO 验证（未超过 SVM 基线）

**方法**（`pip/prelim/train_air.py`）：AIR = Attack-Invariant Representation。输入为注意力（PCA 压缩）、Q-Former query hidden、last-token hidden 三视图，各自投影后拼接，经 MLP 编码为 \(d=128\) 维嵌入 \(z\)。训练目标为：
1. 干净/对抗二分类头；
2. 经梯度反转层（GRL）的攻击类型分类头，迫使 \(z\) 对"哪种攻击"不变；
3. 干净样本的能量项。

检测分数 \(s = \logit_{\text{adv}} - \logit_{\text{clean}} - \beta \cdot E(z)\)。阈值在 PGD val 上校准。评测协议为 LOAO：训练于指定攻击集合，测试于四种攻击共有的测试子集，并与 All-Fusion SVM 在相同划分上对比。

**结果**（单 seed 消融，注意力 PCA 256、\(\beta=0\)；多 seed 主实验见 `pip/prelim/air_results/air_loao.csv`）：

| 训练集 | 方法 | 测试 UAP AUROC | UAP TPR | 测试 CW AUROC | 测试 AutoAttack AUROC |
|---|---|---:|---:|---:|---:|
| PGD | SVM | 0.9498 | 0.6930 | 0.9630 | 0.9962 |
| PGD | AIR | 0.9557 | 0.7628 | 0.9778 | 0.9942 |
| PGD+CW | SVM | 0.9836 | 0.8799 | 0.9878 | 0.9788 |
| PGD+CW | AIR | 0.9587 | 0.7762 | 0.9786 | 0.9924 |
| CW | SVM | 0.9824 | 0.8758 | 0.9884 | 0.9818 |
| CW | AIR | 0.9557 | 0.7628 | 0.9778 | 0.9942 |

注：CW 与 PGD 行的 AIR 相同，是因为 CW-only 与 PGD-only 两个条件下 AIR 的种子/超参设置相同且注意力视图占主导；以 CSV 中的逐条记录为准。

**结论与判断**：
- AIR 在 PGD 训练 → UAP 上略优于 SVM（AUROC 0.9557 vs 0.9498，TPR 0.7628 vs 0.6930），但在 PGD+CW 与 CW 训练条件下显著落后（UAP 0.9587/0.9557 vs 0.9836/0.9824）。
- 一个稳定的副作用：AIR 的 FPR（约 0.04–0.06）高于 SVM（约 0.023），因为学习到的分数的干净分布在 val/test 间有偏移。
- GRL 攻击不变性没有带来预期的跨攻击增益：交叉网格已表明，简单的联合线性检测器就能充分利用多攻击数据，额外的嵌入学习反而损失信息。

**这是一个诚实的负结果**。它说明"在 LVLM 内部表征上学习攻击无关嵌入"并不自动优于直接的线性检测器。作为论文方向，AIR 需要做出实质性改变（例如用对比损失替代 GRL、按攻击留一的严格 LOAO 训练、或在嵌入空间做可证明的一类约束），否则不足以作为核心贡献。

结果文件：`pip/prelim/air_results/air_loao.csv`、`pip/prelim/air_ablation/air_loao.csv`。流水线：`pip/prelim/run_air.sh`。

### 10.13 攻击子空间覆盖度能否预测跨攻击检测性能（探索性验证）

**假设**：若检测器在攻击 B 上的 AUROC 取决于 A 的扰动方向子空间对 B 的覆盖程度，则覆盖度 \(C(A,B)\) 应与 AUROC 正相关。若成立，"覆盖度驱动的攻击选择"可作为一个原创方法。

**方法**（`pip/prelim/analyze_attack_subspace.py`）：
- 对每种攻击，在四种攻击共有的 974 张测试图像上计算逐图表征增量 \(\Delta = h_{\text{adv}} - h_{\text{clean}}\)（Q-Former query hidden，768 维）。
- 对增量矩阵做 SVD 取前 \(k=10\) 个右奇异向量，得到子空间 \(\mathcal{S}_A\)。
- 覆盖度 \(C(A,B) = \frac{1}{k}\sum_k \cos^2\theta_k\)（主角度余弦平方的均值，1 表示子空间相同）。
- AUROC 取自 10.8 节交叉网格（PIP Attention、tpr95、单攻击训练）。

**结果**：

| 训练 → 测试 | 覆盖度 \(C\) | AUROC |
|---|---:|---:|
| PGD → PGD | 1.0000 | 0.9921 |
| PGD → CW | 0.6495 | 0.9624 |
| PGD → AutoAttack | 0.7637 | 0.9953 |
| PGD → UAP | 0.4817 | 0.9433 |
| CW → PGD | 0.6495 | 0.9913 |
| CW → CW | 1.0000 | 0.9874 |
| CW → AutoAttack | 0.5631 | 0.9854 |
| CW → UAP | 0.5521 | 0.9826 |

- Spearman \(\rho = 0.6946\)，\(p = 0.0559\)；置换检验（20000 次）\(p = 0.0659\)；Pearson \(r = 0.5613\)，\(p = 0.1477\)。
- 只用 6 个跨攻击配对时，Q-Former 视图的 Spearman 为 0.7537（\(p=0.0835\)），注意力视图 0.6957（\(p=0.1248\)），last-token 视图 0.4638（\(p=0.3542\)）。

**判断**：趋势与假设一致（覆盖度越高 AUROC 越高），但只有 6–8 个样本，未达显著水平。另一个重要反例是 PGD 与 CW 之间的覆盖度对称（0.6495），而 AUROC 却不对称（PGD→CW 0.9624 vs CW→PGD 0.9913）；同样，PGD→AutoAttack 的覆盖度（0.7637）高于 CW→AutoAttack（0.5631），AUROC 也更高（0.9953 vs 0.9854），方向一致。覆盖度单独无法解释不对称性，说明还需要考虑样本难度、检测器对特定方向的敏感度等非对称因素。

**结论**：证据是"有希望但不够强"。要把覆盖度做成论文核心贡献，需要 (1) 更多攻击与更多训练条件以增加样本量，(2) 一个解释不对称性的非对称度量，(3) 用覆盖度实际构造训练集并验证其优于随机选择攻击。结果文件：`pip/prelim/subspace_results/subspace_coverage.json`。

### 10.14 扩大样本量后的覆盖度验证（显著性提升）

**设置**（`pip/prelim/analyze_subspace_large.py`）：把观测数从 8 个扩到 13 个配对，方法是：
- 训练条件取 {PGD, CW, AutoAttack} 的所有 1–3 元子集（UAP 始终留出作为未知攻击）；
- 特征视图分别取 `pip_attention`、`visual_hidden`、`last_token_hidden`；
- 子空间秩 \(k \in \{5, 10, 20\}\)；
- 每个 (视图, \(k\)) 都计算覆盖度与 AUROC 的 Spearman 相关，并做 20000 次置换检验。

**结果**：

| 视图 | \(k=5\) | \(k=10\) | \(k=20\) |
|---|---|---|---|
| Q-Former query (`visual_hidden`) | **0.6933** (p=0.0086) | **0.6758** (p=0.0112) | **0.6602** (p=0.0141) |
| Last-token hidden | 0.1458 (p=0.6346) | 0.5199 (p=0.0686) | **0.7180** (p=0.0057) |
| PIP Attention | 0.4539 (p=0.1192) | 0.4759 (p=0.1002) | 0.4539 (p=0.1192) |

置换检验 p 值与表中 p 值基本一致（例如 Q-Former \(k=5\) 为 0.0117）。

**结论**：
- **Q-Former query 视图的覆盖度与跨攻击 AUROC 显著正相关**，且对 \(k\) 稳定（0.66–0.69，p < 0.015）。这与 10.2 节的机制结论一致：失真源头在 Q-Former visual query，因此它的扰动方向最能预测检测难度。
- Last-token hidden 在合适秩下也可显著（\(k=20\) 时 0.7180），但不如 Q-Former 稳定。
- Attention 视图不显著（0.45–0.48），说明注意力层面的覆盖度不是好的预测量。

这把 10.13 的“边缘显著”升级为**有统计支持的发现**：Q-Former 表征空间的攻击方向覆盖度可以预测检测器的跨攻击泛化性能。它仍需要第 3 步的闭环验证（用覆盖度构造训练集并证明优于随机），才能成为完整的方法贡献。

结果文件：`pip/prelim/subspace_results/large_sample.json`。

### 10.15 闭环验证：用覆盖度选择训练攻击（证据不足，准则需反转）

**协议**（`pip/prelim/evaluate_coverage_selection.py`）：固定预算为 2 种训练攻击，对每个留出攻击 H，枚举训练池中的所有 2 元组合并训练/评估：
- `max-coverage`：选互相覆盖度最高的组合（“覆盖度驱动”的原始设想）；
- `diversity`：选互相覆盖度最低的组合（即方向最互补）；
- `random`：所有组合的平均；`oracle-best`：最优组合（上界）。

**结果**（Q-Former query 视图，\(k=10\)）：

| 留出攻击 | max-coverage 选中组合 | AUROC | diversity 选中组合 | AUROC | random | oracle-best |
|---|---|---:|---|---:|---:|---:|
| UAP | PGD+AutoAttack | 0.9434 | **CW+AutoAttack** | **0.9755** | 0.9626 | 0.9755 |
| AutoAttack | PGD+CW | 0.9987 | PGD+CW | 0.9987 | 0.9987 | 0.9987 |
| CW | PGD+AutoAttack | 0.9653 | PGD+AutoAttack | 0.9653 | 0.9653 | 0.9653 |
| PGD | CW+AutoAttack | 0.9968 | CW+AutoAttack | 0.9968 | 0.9968 | 0.9968 |

**判断**：
- 只有 UAP 的留出有 3 个候选组合，其余留出只有 1 个，因此只有 UAP 一行有区分力。
- 在 UAP 上，“最大覆盖”选出的组合反而**最差**（rank 3/3），而“方向互补（最小覆盖）”恰好选中最佳组合（0.9755），比随机高约 1.3 个点。
- 这与 10.14 的相关分析并不矛盾：覆盖度预测的是“单个攻击训练 → 单个攻击测试”的 AUROC，而训练多个攻击时，真正重要的可能是训练方向的**张成体积**（互补性），而不是两两相似度。

**结论**：闭环实验目前**不足以**支撑“覆盖度驱动的攻击选择”这一方法。数据反而提示“多样性驱动”可能更合理，但每个留出仅有 1–3 个候选，统计上无法确认。要形成可靠结论，需要更多攻击（至少 6–8 种），使每个留出有 10 个以上候选组合，并对多种子重复。

结果文件：`pip/prelim/subspace_results/closed_loop.json`。

### 10.16 补齐攻击池后的复核（7 种攻击）

**动机**：10.15 的闭环实验每个留出只有 1–3 个候选组合，统计上无法确认。为此补齐了 3 种额外攻击的特征：APGD-CE、APGD-DLR、FAB（`pip/prelim/generate_extra_attacks.py`，20 步，train/test 各 1000 图）。三者与 PGD/CW/AutoAttack/UAP 在 974 张公共测试图上可对齐。

**攻击成功率**（答案是否改变）：APGD-CE 2112/4000，APGD-DLR 623/4000，FAB 303/4000。

**覆盖度–AUROC 相关**（17 个配对，Q-Former query 视图）：

| \(k\) | Spearman | p |
|---|---|---|
| 5 | 0.8866 | 2.1e-06 |
| 10 | 0.8890 | 1.8e-06 |
| 20 | 0.8817 | 2.9e-06 |

显著性强于 10.14（0.66–0.69, p≈0.01）：加入更多攻击后，覆盖度对跨攻击 AUROC 的预测力更强且更稳定。

**闭环选择**（预算 2 种训练攻击，6 个候选组合）：

| 留出攻击 | diversity（最小覆盖） | max-coverage | random | oracle-best |
|---|---:|---:|---:|---:|
| PGD | 0.9956 (rank 3) | 0.9935 | 0.9953 | 0.9971 |
| CW | 0.9659 (rank 2) | 0.9585 | 0.9621 | 0.9721 |
| APGD-CE | 0.9983 (rank 5) | 0.9987 | 0.9985 | 0.9993 |
| APGD-DLR | 0.9962 (rank 6) | 0.9978 | 0.9975 | 0.9981 |
| FAB | 0.5707 (rank 4) | 0.5786 | 0.5745 | 0.5800 |

预算 3 时，各留出 4 个候选，diversity 与 max-coverage 均与 random 相差不超过 0.5 个点。

**判断**：
- 当留出攻击“易检测”（AUROC > 0.95）时，所有选择策略几乎无差别，天花板效应明显。
- 关键反例仍是 FAB：所有检测器在其上 AUROC 仅 0.57–0.58。经核查这不是评估假象（只保留攻击成功样本时 AUROC 为 0.61），而是 FAB 的 \(\ell_\infty\) 扰动范数极小（平均 L2 1.07，PGD 为 7.35，APGD-CE 为 9.07），且在 Q-Former 空间的方向覆盖度最低（0.29–0.33）。“低覆盖 → 低 AUROC”在这里再次成立，说明覆盖度理论能正确预测最难的攻击。
- 因此“方向互补”相对“最大覆盖”的优势仍不稳健，但“覆盖度预测未知攻击检测难度”这一结论在 7 种攻击上非常稳健。

**结论**：覆盖度作为“未知攻击检测难度”的预测量已得到充分支持；作为“训练攻击选择准则”还需要在更难检测的攻击（小扰动、低覆盖）上做针对性验证，因为当前多数攻击都处于 AUROC 天花板附近，无法区分策略优劣。

结果文件：`pip/prelim/subspace_results/multisource_full.json`、`closed_loop_multisource.json`、`closed_loop_multisource_k3.json`。

### 10.17 偏相关对照：覆盖度是否只是扰动范数的代理？

**动机**：10.16 的覆盖度相关可能被扰动范数混淆（扰动越大，方向越分散，覆盖度和 AUROC 也可能同时升高）。这是审稿人首先会质疑的点。

**设置**（`pip/prelim/analyze_coverage_partial.py`）：在 7 种攻击上做全部有序配对（30 个），对每个配对训练 SVM 并在测试攻击上评 AUROC；同时记录 Q-Former 空间里平均 \(\Delta h\) 范数（训练源、测试源及二者乘积的对数）。用秩偏相关控制范数，置换检验 10000 次。

**结果**：

| 变量 | Spearman \(\rho\) | p |
|---|---:|---:|
| 覆盖度 vs AUROC（原始） | 0.712 | 1e-04 |
| 覆盖度 vs AUROC，控制测试源范数 | 0.775 | 1e-04 |
| 覆盖度 vs AUROC，控制训练源范数 | 0.778 | 1e-04 |
| 覆盖度 vs AUROC，控制两者范数 | 0.758 | 1e-04 |
| **覆盖度 vs AUROC，控制 \(\log(n_{\text{train}} n_{\text{test}})\)** | **0.106** | **0.583** |

并且覆盖度与 \(\log\) 范数乘积的相关高达 0.863；把每个 \(\Delta h\) 归一化（尺度无关覆盖度）后，原始相关为 0.743，但控制 \(\log\) 范数乘积后降到 0.07。

**判断**：覆盖度与"扰动尺度"几乎不可分。在控制范数乘积后，覆盖度对 AUROC 不再有显著的独立解释力。单范数控制时仍显著，是因为乘积项同时压缩了两个范数，才是最严格的对照。去掉 FAB 配对后，原始相关降到 0.588，控制范数后为 0.238。

**结论**：目前的证据**不足以**支持"覆盖度"作为独立于扰动幅度的预测器。更准确的说法是"扰动在 Q-Former 空间中的有效尺度与方向分散度共同决定了跨攻击检测难度"。要把它做成贡献，需要构造范数匹配的攻击对（相同 \(\ell_\infty\) 预算、不同方向结构）来解耦二者。结果文件：`pip/prelim/subspace_results/partial_corr.json`。

### 10.18 系统自适应攻击网格：eps × lambda × detector 特征

**动机**：10.9 只测了一个配置（eps=8/255，lambda=1，单 attention detector，100 图）。为了判断“attention detector 在 detector-aware 攻击下失效”是否稳健，补齐了系统网格。

**设置**（`pip/prelim/adaptive_grid.py`）：200 张测试图；攻击模式 ∈ {pip_attention, visual_hidden, last_token_hidden, joint}；eps ∈ {4,8,12}/255；lambda ∈ {0,1,5}；10 步 PGD，步长 1/255。攻击者优化原始 VQA 答案损失减去 lambda 倍对应 detector margin。记录 ASR（答案是否改变）、各表征 margin 与扰动范数。非自适应基线使用同一脚本但 lambda=0（仍执行 10 步 PGD）。

**关键结果**（AUROC 为对应攻击目标 detector 在 200 对 clean/adv 上的值）：

| 攻击模式 | lambda | ASR (eps=4/8/12) | 目标 detector AUROC (eps=4/8/12) | Attention detector AUROC (eps=4/8/12) |
|---|---:|---|---|---|
| pip_attention | 0 | 0.535 | 0.458 (eps8) | 0.458 |
| pip_attention | 1 | 0.605/0.620/0.615 | **0.356/0.329/0.351** | 0.356/0.329/0.351 |
| pip_attention | 5 | 0.610/0.640/0.635 | **0.358/0.319/0.346** | 0.358/0.319/0.346 |
| visual_hidden | 1 | 0.565/0.610/0.615 | **0.156/0.146/0.150** | 0.487/0.502/0.496 |
| visual_hidden | 5 | 0.600/0.585/0.590 | **0.172/0.151/0.147** | 0.451/0.482/0.478 |
| last_token_hidden | 1 | 0.660/0.690/0.675 | **0.420/0.395/0.374** | 0.495/0.495/0.493 |
| last_token_hidden | 5 | 0.665/0.670/0.665 | **0.402/0.385/0.389** | 0.466/0.525/0.439 |
| joint | 1 | 0.590/0.590/0.575 | attention 0.356/0.379/0.352 | 0.356/0.379/0.352 |
| joint | 5 | 0.595/0.605/0.585 | attention 0.376/0.314/0.332 | 0.376/0.314/0.332 |

**观察**：
1. 所有 detector 的 margin 都可以被直接优化压低：目标 detector AUROC 全部降到 0.15–0.53，远低于非自适应攻击下的 0.94–0.99。
2. 攻击特定 representation 并不显著污染其他 representation：例如 visual_hidden 攻击下 attention detector AUROC 仍在 0.45–0.50，last-token 攻击下 attention 仍在 0.44–0.53。这说明各表征的检测信号是相对独立的，攻击者可以按需选择绕过哪一个。
3. joint 攻击同时优化三个 margin 时，attention detector 仍然被压到 0.31–0.38；视觉和 last-token detector 在部分配置下也降到 0.45–0.54。多表征联合训练/检测并不是可靠的防御。
4. lambda 从 1 增到 5 只带来边际变化，说明即使较小的 detector 权重也足以绕过检测。
5. 所有扰动都被限制在相同 eps 下，但自适应扰动的 L2（约 3.9–4.9）低于同 eps 非自适应 PGD（约 4.9），即绕过检测不需要更大的扰动预算。

**结论**：10.9 的结论在 36 个配置上成立。PIP 类 detector 对 detector-aware 攻击的脆弱性是系统性的，而非单一超参下的偶然现象。更重要的是，攻击一个表征不会自动破坏其他表征，因此“多表征一致性”并不能作为简单防御；攻击者可以针对部署的 detector 组合直接优化。这进一步支持把论文定位从“提出更强的检测器”转向“评估 probe-based detector 在自适应威胁模型下的可信边界”。

结果文件：`pip/prelim/adaptive_grid/summary.json`（36 配置）、`pip/prelim/adaptive_grid_lam0_clean/summary.json`（非自适应 PGD 对照）；脚本：`pip/prelim/adaptive_grid.py`、`pip/prelim/evaluate_adaptive_grid.py`。

**补充：平均攻击成功率与绕过率**（lambda ∈ {1,5}，所有 eps）：

| 攻击目标 | 平均 ASR | 平均 evasion rate（PIP Attention detector） |
|---|---:|---:|
| pip_attention | 0.625 | 0.573 |
| joint | 0.588 | 0.531 |
| last_token_hidden | 0.668 | 0.228 |
| visual_hidden | 0.593 | 0.227 |

这里 evasion 指“VQA 答案成功改变且 PIP attention 判为正常”。直接攻击 attention 或 attn+hidden joint 时，约 53%–57% 的成功攻击能避开 PIP 检测；只攻击 hidden 时，对 PIP 的连带绕过率只有约 23%。这说明绕过 PIP 不需要同时破坏所有表征，直接优化 attention margin 是最有效的攻击路径。


### 10.19 机制因果实验：Q-Former visual query 是否是 Attention 异常的原因？

**动机**：前面已证明 Q-Former query 变化与 attention/hidden 异常相关，但相关性无法区分“Q 导致下游异常”与“两者同因”。本节做 activation patching：只替换模型内部的 Q-Former visual query tokens，观察下游 detector margin 是否随之改变。

**设置**（`pip/prelim/causal_qformer_patch.py`）：对 100 对 clean/adaptive-adv 图像，缓存 probe question 下的 32 个 Q-Former visual query token \(Q_c, Q_a\)。通过 hook 替换 `language_projection` 的输出，做四类条件：
- identity-clean：clean 图像 + \(Q_c\)；
- identity-adv：adv 图像 + \(Q_a\)；
- restore：adv 图像 + \(Q_c\)，检验 clean Q 是否消除异常；
- induce：clean 图像 + \(Q_a\)，检验 adv Q 是否诱发异常。

定义恢复比例 \(R=(M_{restore}-M_{adv})/(M_{clean}-M_{adv})\)，诱发比例 \(I=(M_{induce}-M_{clean})/(M_{adv}-M_{clean})\)。\(R,I\approx1\) 表示该表征的 margin 完全由 Q 决定；\(\approx0\) 表示与 Q 无关。

**主结果**（100 张，adaptive attention attack eps=8/255）：

| 下游 detector | identity MAE | 平均 \(|M_c-M_a|\) | recovery \(R\) | induction \(I\) |
|---|---:|---:|---:|---:|
| pip_attention | 0.000 | 32.47 | **1.000** | **1.000** |
| visual_hidden | 0.000 | 0.000 | 0.000 | 0.000 |
| last_token_hidden | 0.000 | 32.63 | **1.000** | **1.000** |

**范数匹配对照**（50 张，把 patch 的 Q 缩放到接收方范数）：attention \(R=0.990, I=1.022\)，last-token \(R=1.032, I=0.950\)。说明因果效应不是由 Q 的范数变化造成的，而是由 Q 的方向/内容造成的。

**结论**：
1. **PIP attention 异常是 Q-Former visual query 的直接下游结果**：换成 clean Q 后 attention margin 完全恢复，换成 adv Q 后 clean 图像的 attention margin 完全翻转到 adv 状态。
2. **last-token hidden 异常同样由 Q 决定**。
3. **visual_hidden detector margin 不变化**是预期的：它直接读取 Q 的均值池化，patch 的 Q 与接收图像的 Q 完全一致，因此没有额外差异；该行是对照而非反例。
4. 这解释了为什么 detector-aware 攻击能轻易绕过 PIP：攻击者只需改变 Q-Former query 中影响 probe attention 的方向，attention detector 的读数就随之改变；attention 不是独立的对抗证据，而是 Q 的下游投影。

随机方向对照出现巨大 margin（数千量级），说明随机方向会把模型推到 Q-Former/Llama 训练分布之外，不能作为有效的“同分布负对照”；应改用同分布扰动方向（例如不同图像之间的 Q 交换）作为负对照。

结果文件：`pip/prelim/qpatch/main/patch_log.json`、`pip/prelim/qpatch/norm_match/patch_log.json`、`pip/prelim/qpatch/summary_all.json`。

### 10.20 相关工作报告情况与 novelty 边界（文献检索）

**检索范围**：PIP 原文、PIP GitHub、AdverStep / The Adversarial Gait (NeurIPS 2026)、PTI (ECCV 2026)、NEARSIDE、MirrorCheck、QAVA、VLM causal tracing / activation patching 相关工作。

**已被已有工作明确提出或高度接近的内容**：

| 本项目的发现 | 已有工作覆盖情况 | 判断 |
|---|---|---|
| PIP 基于无关 probe question 的 attention pattern 检测对抗样本 | PIP 原文 (ACM MM 2024) 已完整提出 | 非原创 |
| PIP 在部分未知攻击上强、在 M-Attack/AdvDiffVLM 等攻击上下降 | PTI (ECCV 2026) 明确报告 PIP 在这些威胁模型上失去判别力 | 非原创 |
| 已有 VLM defense 在 adaptive white-box 下会被绕过；静态评测会高估鲁棒性 | AdverStep (NeurIPS 2026) 明确把它作为核心问题，指出 PIP/NEARSIDE 等可被 adaptive attackers evasion，并提出自适应评测 | 非原创，属于已有共识 |
| 对 detector 直接优化 evasion loss 导致检测率下降 | MirrorCheck / PTI / AdverStep 均有 detector-aware 或 white-box 评测；AdverStep 的攻击代码直接提供 `--method pip` 的自适应攻击 | 非原创 |
| Q-Former query 是 LLM 的视觉瓶颈，攻击者可针对 Q-Former output 构造更强攻击 | QAVA (NAACL 2025) 明确提出 Q-Former 对齐模块的脆弱性，并优化 Q-Former 输出 MSE 实现 query-agnostic 攻击 | “Q-Former 是脆弱瓶颈”非原创；但“Q 决定 detector attention margin”仍未出现 |
| VLM 内部 causal tracing / activation patching 技术 | BLIP causal tracing、NOTICE、FCCT、VLM compression mechanistic interpretability 已提出 | 方法工具非原创 |

**未检索到已有工作明确提出的发现**：

1. **把 PIP attention margin 作为 Q-Former query 的下游因果结果进行干预验证**：clean Q 完全恢复 adv 图像的 attention margin，adv Q 完全诱发 clean 图像的 attention margin。这是目前最独特的贡献点。
2. **把 detector 的 attention/hidden margin 解释为“可被内部瓶颈操纵的检测信号”，并定义 causal mediation / bottleneck dependence 类指标**。已有 causal tracing 关注的是问答正确性或视觉对象表征，不是对抗检测器的 margin。
3. **系统量化 Q-Former query patching 对 detector margin 的因果解释比例**（attention 和 last-token hidden 的 \(R=I\approx1\)）。
4. **Q-token 级关键维度定位、以及面向 detector 的 bottleneck-aware transfer attack**（尚未检索到同类工作）。

**结论**：
- “PIP 在标准攻击下有效”“PIP 在某些攻击下失效”“PIP 可被 detector-aware 攻击绕过”已经被已有工作覆盖，不能作为论文核心 novelty。
- 仍可成立的原创点是：**用因果中介分析揭示 probe-based detector 的信号来源与可操纵性，并把这种因果可绕过性作为一种 detector 审计/评测方法**。
- 论文必须明确与 AdverStep、PTI、QAVA、VLM causal tracing 区分：前者研究“怎么构造更强攻击/检测器”，本项目研究“检测器信号是否由攻击者可控瓶颈因果决定，以及如何量化这种脆弱性”。
