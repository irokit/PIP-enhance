#!/usr/bin/env bash
# Full large-scale pilot: same-attack + cross-attack + false-positive analysis.
# All GPU stages run on 2x RTX 4090 via torchrun.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-$(cd .. && pwd)/.venv/bin/python}
export PIP_DTYPE=${PIP_DTYPE:-bf16}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
NUM_GPUS=${NUM_GPUS:-2}
LVLM_ROOT=${1:-$(cd .. && pwd)/huggingface_model}
IMAGE_ROOT=${2:-$(cd .. && pwd)/coco_images}
NUM_SAMPLES=${NUM_SAMPLES:-5000}
BASE_ANNOTATION=${BASE_ANNOTATION:-annotation/vqav2_ref_5000.json}
PGD_STEPS=${PGD_STEPS:-8}
PGD_EPS=${PGD_EPS:-8}
CW_ITERS=${CW_ITERS:-12}
PILOT_DIR=${PILOT_DIR:-prelim/data_5000}
CROSS_DIR=${CROSS_DIR:-prelim/data_cross_attack_5000}
FP_DIR=${FP_DIR:-prelim/fp_analysis_5000}

### 1. Prepare a 5000-image annotation, split 3000/1000/1000.
$PYTHON prelim/prepare_pilot.py --annotation "$BASE_ANNOTATION" \
  --num-samples "$NUM_SAMPLES" --output prelim/annotation/pilot_5000.json

### 2. Same-attack (PGD) experiment.
rm -rf "$PILOT_DIR/images" "$PILOT_DIR/features" "$PILOT_DIR"/pgd_meta*.json "$PILOT_DIR/svm"
$PYTHON -m torch.distributed.run --nproc_per_node="$NUM_GPUS" --master_port=${MASTER_PORT1:-29521} \
  prelim/generate_pgd.py --annotation prelim/annotation/pilot_5000.json \
  --image-root "$IMAGE_ROOT" --lvlm-root "$LVLM_ROOT" --output-dir "$PILOT_DIR" \
  --pgd-steps "$PGD_STEPS" --pgd-eps "$PGD_EPS"
$PYTHON prelim/merge_shards.py --data-dir "$PILOT_DIR" --kind pgd
$PYTHON -m torch.distributed.run --nproc_per_node="$NUM_GPUS" --master_port=${MASTER_PORT2:-29522} \
  prelim/extract_features.py --data-dir "$PILOT_DIR" \
  --annotation prelim/annotation/pilot_5000.json --lvlm-root "$LVLM_ROOT" --attacks pgd
$PYTHON prelim/merge_shards.py --data-dir "$PILOT_DIR" --kind feature
$PYTHON prelim/evaluate_svm.py --data-dir "$PILOT_DIR" --svm-dir "$PILOT_DIR/svm"

### 3. Cross-attack (PGD <-> CW) experiment.
rm -rf "$CROSS_DIR/images" "$CROSS_DIR/features" "$CROSS_DIR"/*meta*.json "$CROSS_DIR/svm"
$PYTHON -m torch.distributed.run --nproc_per_node="$NUM_GPUS" --master_port=${MASTER_PORT3:-29523} \
  prelim/generate_attacks.py --annotation prelim/annotation/pilot_5000.json \
  --image-root "$IMAGE_ROOT" --lvlm-root "$LVLM_ROOT" --output-dir "$CROSS_DIR" \
  --attacks pgd cw --pgd-steps "$PGD_STEPS" --pgd-eps "$PGD_EPS" --cw-iters "$CW_ITERS"
$PYTHON prelim/merge_shards.py --data-dir "$CROSS_DIR" --kind pgd
$PYTHON prelim/merge_shards.py --data-dir "$CROSS_DIR" --kind cw
$PYTHON -m torch.distributed.run --nproc_per_node="$NUM_GPUS" --master_port=${MASTER_PORT4:-29524} \
  prelim/extract_features.py --data-dir "$CROSS_DIR" \
  --annotation prelim/annotation/pilot_5000.json --lvlm-root "$LVLM_ROOT" --attacks pgd cw
$PYTHON prelim/merge_shards.py --data-dir "$CROSS_DIR" --kind feature
$PYTHON prelim/evaluate_cross_attack.py --data-dir "$CROSS_DIR" --svm-dir "$CROSS_DIR/svm"

### 4. Precision at low clean:adv ratios and false-positive analysis.
$PYTHON prelim/evaluate_precision_at_ratio.py --pilot-dir "$PILOT_DIR" --cross-dir "$CROSS_DIR" --out-dir "$CROSS_DIR/svm"
$PYTHON prelim/analyze_false_positives.py --pilot-dir "$PILOT_DIR" --cross-dir "$CROSS_DIR" --out-dir "$FP_DIR"
