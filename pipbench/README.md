# pipbench：StatInv 论文复现代码与结果

本目录包含论文《StatInv：面向 LVLM 对抗样本检测的注意力统计量不变表示》所用的绘图脚本、核心分析脚本与精简结果工件。

## 目录结构

```
pipbench/
├── figures/               # 论文中的三张图及其生成脚本
│   ├── fig12_attention_symmetric_readout.png
│   ├── fig5_statinv_matched_fpr_pgd.png
│   ├── fig11_statinv_ablation.png
│   ├── make_attention_stat_figure.py
│   ├── make_statinv_figures.py
│   └── make_ablation_figures.py
├── scripts/               # 论文结果对应的评测与统计分析脚本
└── results_paper/         # 论文正文所用的全部 JSON/CSV 结果工件（约 1 MB）
    ├── equal_budget_grid/ # 同 FPR 指标、配对 bootstrap CI
    ├── statinv_grid/      # 统计量消融、等维 PCA 对照、同 FPR 与 bootstrap
    ├── cross_arch/        # 跨架构自身 PGD 评测、ASR 匹配、DeepSets、打乱测试
    └── extension_experiments/
```

## 复现说明

- 论文主文件为 `IEEEtran中文模板/conference_041818.tex`（IEEEtran 中文模板，CTEX + Fandol），在该目录下编译命令：
  `xelatex -interaction=nonstopmode conference_041818.tex`（连编两次以解析交叉引用与参考文献）。
- 评价指标与统计结果均保存在 `results_paper/` 下，脚本默认读取/写入该目录。
- 大规模特征缓存（`.npz`、对抗图像等，约 16 GB）未入库；若需从零重跑实验，需按 `pip/` 中的原始复现流程重新生成缓存。
