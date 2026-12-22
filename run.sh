#!/usr/bin/env bash
# Train AEGIR on one scene, evaluate the held-out views, and optionally render a fly-through.
#
#   ./run.sh <scene_dir> <dataset: hypersim|scannetpp> <dn_splatter_checkpoint> <output_dir> [gpu] [video: true|false]
set -euo pipefail

SCENE=$1; DATASET=$2; DN_CKPT=$3; OUT=$4; GPU=${5:-0}; VIDEO=${6:-false}
export CUDA_VISIBLE_DEVICES=$GPU

python train.py -s "$SCENE" -m "$OUT" --dataset "$DATASET" --dn_splatter_checkpoint "$DN_CKPT"
python render.py -m "$OUT" --eval --skip_train
if [ "$VIDEO" = "true" ]; then
    python render_video.py -m "$OUT"
fi
