#!/usr/bin/env bash
# Cross-attack generalization pilot: train SVM on PGD, test on CW and vice versa.
set -euo pipefail
cd "$(dirname "$0")"
PYTHON=${PYTHON:-$(cd .. && pwd)/.venv/bin/python}
export PIP_DTYPE=${PIP_DTYPE:-bf16}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
NUM_GPUS=${NUM_GPUS:-2}
LVLM_ROOT=${1:-$(cd .. && pwd)/huggingface_model}
IMAGE_ROOT=${2:-$(cd .. && pwd)/coco_images}
NUM_SAMPLES=${NUM_SAMPLES:-500}
PGD_STEPS=${PGD_STEPS:-8}
PGD_EPS=${PGD_EPS:-8}
CW_ITERS=${CW_ITERS:-12}
DATA_DIR=${DATA_DIR:-prelim/data_cross_attack}

$PYTHON prelim/prepare_pilot.py --num-samples "$NUM_SAMPLES" --output prelim/annotation/pilot_cross_attack.json

rm -rf "$DATA_DIR/images" "$DATA_DIR/features" "$DATA_DIR"/*meta*.json "$DATA_DIR/svm"

# Same clean images and splits; only attack method differs.
$PYTHON -m torch.distributed.run --nproc_per_node="$NUM_GPUS" --master_port=${MASTER_PORT:-29511} \
  prelim/generate_attacks.py --annotation prelim/annotation/pilot_cross_attack.json \
  --image-root "$IMAGE_ROOT" --lvlm-root "$LVLM_ROOT" --output-dir "$DATA_DIR" \
  --attacks pgd cw --pgd-steps "$PGD_STEPS" --pgd-eps "$PGD_EPS" --cw-iters "$CW_ITERS"
$PYTHON prelim/merge_shards.py --data-dir "$DATA_DIR" --kind pgd
$PYTHON prelim/merge_shards.py --data-dir "$DATA_DIR" --kind cw

$PYTHON -m torch.distributed.run --nproc_per_node="$NUM_GPUS" --master_port=${MASTER_PORT:-29512} \
  prelim/extract_features.py --data-dir "$DATA_DIR" \
  --annotation prelim/annotation/pilot_cross_attack.json --lvlm-root "$LVLM_ROOT" \
  --attacks pgd cw
$PYTHON prelim/merge_shards.py --data-dir "$DATA_DIR" --kind feature

$PYTHON prelim/evaluate_cross_attack.py --data-dir "$DATA_DIR" --svm-dir "$DATA_DIR/svm"
