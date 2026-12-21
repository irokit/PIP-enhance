# pipbench automatic report

## Included tables

- `eval_svm.json`: unified SVM detector results on PGD/CW/AutoAttack/UAP
- `nearside.json`: single attacking-direction baseline
- `standard_detection.csv`: 1 rows
- `nearside_baseline.csv`: 0 rows
- `adaptive_attack.csv`: 108 rows
- `causal_patching.csv`: 9 rows

## Key observations

- Detector-aware attack drops PIP attention AUROC to 0.407 (λ=5).
- Causal Q-Former patching: attention recovery=1.000, induction=1.000.

Figures are in `pipbench/figures/`.


## Deliverables

- `results/standard_detection.csv`: unified SVM detector results
- `results/nearside_baseline.csv`: single attacking-direction baseline
- `results/adaptive_attack.csv`: detector-aware attack grid
- `results/causal_patching.csv`: Q-Former causal mediation ratios
- `figures/detection_auroc_by_attack.png`, `figures/adaptive_evasion.png`, `figures/causal_patching.png`
