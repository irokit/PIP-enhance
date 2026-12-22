# pipbench：LVLM 对抗样本检测统一基准

`pipbench` 把项目中分散的攻击生成、特征提取、检测器训练、自适应攻击、因果审计和结果整理流程整合为一个可复现实验平台，面向算法岗简历展示。它不修改原始 PIP 实验数据，所有新产物统一写到仓库根目录 `pipbench/`。

## 目录

```
pipbench/
├── cli.py                      # 统一 CLI 入口
├── configs/default.yaml        # 默认参数配置
├── scripts/
│   ├── common.py               # 特征读取、指标计算
│   ├── eval_svm.py             # 统一 SVM 检测评测
│   ├── evaluate_extended_training_grid.py
│   │                           # 多攻击训练网格评测
│   ├── extract_flan_features.py # Flan-T5-XL 特征提取
│   ├── train_flan_detectors.py # Flan-T5-XL 检测器训练
│   ├── nearside.py             # NEARSIDE 单攻击方向基线
│   ├── qava_attack.py          # QAVA-like Q-Former 瓶颈攻击
│   ├── run_attacks.py          # 攻击任务 adapter
│   ├── run_audit.py            # 因果 patching adapter
│   ├── causal_gait.py          # Vicuna Q-gait 因果测量
│   ├── strict_causal_gait.py   # 严格 self-target 四条件 patching
│   ├── joint_q_subspace.py     # 联合 Q 子空间干预
│   ├── joint_q_flan.py         # Flan-T5-XL 联合 Q 干预
│   ├── make_report.py          # 表格与图汇总
│   └── smoke.py                # CPU 冒烟测试
├── results/                    # 输出与缓存目录（大文件未入库）
├── figures/                    # 自动生成的图表
└── reports/                    # Markdown 报告
```

论文所需的精简结果快照放在 `pipbench/results/extension_experiments/kept/`、`pipbench/results/flan_t5_xl_detectors_metrics/summary.json` 和 `pipbench/results/flan_t5_xl_detectors_multiattn_metrics/summary.json`。原始特征缓存与大规模实验产物保留在本地，不纳入仓库。

## 快速开始

在项目根目录执行：

```bash
# 1. 汇总已有实验结果并生成图表/报告
.venv/bin/python -m pipbench.cli report

# 2. 跨攻击统一检测评测（PGD/CW/AutoAttack/UAP）
OMP_NUM_THREADS=6 .venv/bin/python -m pipbench.cli eval

# 3. 多攻击训练网格评测
.venv/bin/python -m pipbench.cli multiattack

# 4. NEARSIDE 单方向基线评测（支持 --block pip_attention / visual_hidden / last_token_hidden）
OMP_NUM_THREADS=6 .venv/bin/python -m pipbench.scripts.nearside --block last_token_hidden --out pipbench/results/nearside.json

# 5. QAVA-like bottleneck attack（用 4 个无关的 probe question）
PIP_DTYPE=bf16 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
.venv/bin/python -m pipbench.cli attack --kind qava --limit 20 --eps255 8 --steps 20 \
  --out-dir pipbench/results/qava_attack_smoke

# 6. 检测器感知的自适应攻击
.venv/bin/python -m pipbench.cli attack --kind adaptive --limit 20 --eps255 8 --steps 10 \
  --mode pip_attention --lam 1 --out-dir pipbench/results/adaptive_smoke

# 7. CPU-only 冒烟测试
.venv/bin/python -m pipbench.cli smoke
```

## 指标口径

所有检测评测统一输出：

- AUROC / AUCPR
- TPR@1%FPR、FPR@95%TPR
- TPR@threshold、FPR@threshold
- Precision@10:1（低基础率场景，正常:攻击 = 10:1 时的精确率近似）

阈值只在训练攻击的验证 split 上选取，不在测试攻击上调参。

## 研究叙事

1. 现有 PIP / hidden detector 在标准攻击上有效。
2. NEARSIDE 基线展示简单攻击方向向量的泛化边界。
3. QAVA-like 攻击不读检测器梯度，只扰动 Q-Former bottleneck，衡量跨攻击与跨检测器鲁棒性。
4. 多攻击训练网格比较攻击覆盖与样本数量对跨攻击检测的影响。
5. 自适应攻击与因果 patching 说明当前检测器的白盒脆弱性和特征来源。
6. `report` 子命令把上述结果自动汇总成简历展示所需的表格和图表。

## 边界说明

- NEARSIDE 当前版本基于缓存特征，使用 LLM last-token hidden direction；支持 `--block` 切换到 attention / Q-Former hidden。
- QAVA-like 攻击是 query-agnostic 的 Q-Former 输出 MSE 攻击，不等同于原始 QAVA 论文的完整训练目标；为适配 24GB GPU，ViT encoder 使用逐层 gradient checkpointing，并把多个 prompt 的 Q-Former 梯度累加到同一扰动上。
- `attack --kind adaptive` 复用 `pip/prelim/adaptive_grid.py` 的白盒 detector-aware PGD。
- 已删除 PICD/QICD/多版 sanitizer 等阴性探索脚本；结论保留在 `RESEARCH_REPORT.md`，如需复现可从 Git 历史或本地归档取回。
