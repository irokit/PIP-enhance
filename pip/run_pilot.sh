#!/usr/bin/env bash
# Two-GPU pilot: PGD generation + feature extraction are sharded over 2 RTX 4090s.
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
DATA_DIR=${DATA_DIR:-prelim/data}

$PYTHON prelim/prepare_pilot.py --num-samples "$NUM_SAMPLES" --output prelim/annotation/pilot.json

# Fresh run: remove stale images/features/metadata so shards cannot mix with old data.
rm -rf "$DATA_DIR/images" "$DATA_DIR/features" "$DATA_DIR"/pgd_meta*.json "$DATA_DIR"/feature_meta*.json

$PYTHON -m torch.distributed.run --nproc_per_node="$NUM_GPUS" --master_port=${MASTER_PORT:-29501} \
  prelim/generate_pgd.py --annotation prelim/annotation/pilot.json \
  --image-root "$IMAGE_ROOT" --lvlm-root "$LVLM_ROOT" --output-dir "$DATA_DIR" \
  --pgd-steps "$PGD_STEPS" --pgd-eps "$PGD_EPS"
$PYTHON prelim/merge_shards.py --data-dir "$DATA_DIR" --kind pgd

$PYTHON -m torch.distributed.run --nproc_per_node="$NUM_GPUS" --master_port=${MASTER_PORT:-29502} \
  prelim/extract_features.py --data-dir "$DATA_DIR" \
  --annotation prelim/annotation/pilot.json --lvlm-root "$LVLM_ROOT" --attacks pgd
$PYTHON prelim/merge_shards.py --data-dir "$DATA_DIR" --kind feature

$PYTHON prelim/evaluate_svm.py --data-dir "$DATA_DIR" --svm-dir "$DATA_DIR/svm"
