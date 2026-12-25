#!/bin/bash
# SLAM3R + 3DETR training on a Slurm cluster (Rutgers Amarel). Needs the finished dataset from dataset_prep/arkit.sh.
#   bash training/train.sh setup     install PyTorch and download the SLAM3R + DINOv2 weights (once, login node, ~8 GB)
#   bash training/train.sh gpus      list the GPU nodes and their types
#   bash training/train.sh smoke     short GPU test on the 5-video smoke dataset; prints how long the full run will take
#   bash training/train.sh run       full training + evaluation (run it again to continue if it ever stops)
#   bash training/train.sh status    progress
#   bash training/train.sh results   show the results and copy them to ~/arkit_results
# Settings: CONFIG=full|slam3r_only  PARTITION=gpu  CONSTRAINT=<node feature>  TIME=1-00:00:00  MEM=48G  CPUS=8  EPOCHS=14
set -euo pipefail
export ARKIT_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export TRAIN_PY="${TRAIN_PY:-$HOME/miniforge3/envs/slam3r3detr/bin/python}"
export PYTHONNOUSERSITE=1
SCRATCH="${SCRATCH:-/scratch/$USER}"
WEIGHTS="${WEIGHTS:-$HOME/arkit_weights}"
REPO="$(dirname "$ARKIT_CODE")"
PARTITION="${PARTITION:-gpu}"; CONFIG="${CONFIG:-full}"
RUN="$SCRATCH/arkit_runs/$CONFIG"; SMOKE="$SCRATCH/arkit_runs/smoke_$CONFIG"

need() { [ -x "$TRAIN_PY" ] && [ -f "$WEIGHTS/slam3r_i2p/model.safetensors" ] || { echo "run 'bash training/train.sh setup' first"; exit 1; }; }
submit() {   # name, out dir, time, dataset, extra arguments...
  local name=$1 out=$2 time=$3 data=$4; shift 4
  [ -f "$data/dataset_info.json" ] || { echo "dataset not found or not finished: $data"; exit 1; }
  if squeue -h -u "$USER" -o %j 2>/dev/null | grep -x "$name" > /dev/null; then echo "$name is already queued or running (bash training/train.sh status)"; exit 1; fi
  mkdir -p "$out"
  local job
  job=$(sbatch --parsable --job-name="$name" --partition="$PARTITION" --gres=gpu:1 ${CONSTRAINT:+--constraint="$CONSTRAINT"} \
        --cpus-per-task="${CPUS:-8}" --mem="${MEM:-48G}" --time="$time" --output="$out/train.log" \
        "$ARKIT_CODE/train.sbatch" --data "$data" --weights "$WEIGHTS" --config "$CONFIG" --out "$out" "$@")
  echo "submitted $name: job ${job%%;*}"
  echo "watch it: tail -f $out/train.log"
}

case "${1:-help}" in
  setup)
    [ -x "$HOME/miniforge3/bin/conda" ] || { echo "run 'bash dataset_prep/arkit.sh setup' first"; exit 1; }
    [ -x "$TRAIN_PY" ] || "$HOME/miniforge3/bin/conda" create -y -n slam3r3detr python=3.11 pip
    # exact versions, all with wheels for old Linux releases (glibc 2.17); CUDA 11.8 runs on old and new GPU drivers
    "$TRAIN_PY" -m pip install --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cu118 torch==2.5.1+cu118 torchvision==0.20.1+cu118 -r "$REPO/requirements.txt"
    "$TRAIN_PY" - "$WEIGHTS" <<'PY'
import sys
from huggingface_hub import snapshot_download
w = sys.argv[1]
snapshot_download('siyan824/slam3r_i2p', local_dir=f'{w}/slam3r_i2p', allow_patterns=['config.json', 'model.safetensors'])
snapshot_download('facebook/dinov2-with-registers-base', local_dir=f'{w}/dinov2', allow_patterns=['config.json', 'model.safetensors'])
PY
    cd "$ARKIT_CODE" && "$TRAIN_PY" -c "import torch, transformers, train_3detr; from slam3r.models import Image2PointsModel; print('SETUP OK: PyTorch', torch.__version__)"
    ;;
  gpus) sinfo -p "$PARTITION" -o "%.6D %.12T %.30G %.12l %f" ;;
  smoke)
    need; rm -rf "$SMOKE"
    submit "3detr_smoke" "$SMOKE" 01:00:00 "$SCRATCH/arkit_smoke/dataset" --steps 60 --evals 2 --log-every 10 --save-every 30 --final-frames 200 \
           --project "$SCRATCH/arkit/dataset/train.jsonl" ;;
  run) need; submit "3detr_$CONFIG" "$RUN" "${TIME:-1-00:00:00}" "$SCRATCH/arkit/dataset" --epochs "${EPOCHS:-14}" ;;
  status)
    squeue -u "$USER" || true
    for d in "$SMOKE" "$RUN"; do [ -f "$d/train.log" ] && { echo "== $d"; grep -E "^step|validation|DONE|Error|already" "$d/train.log" | tail -4; } || true; done ;;
  results)
    [ -f "$RUN/results.json" ] || { echo "not finished yet: bash training/train.sh status"; exit 1; }
    cat "$RUN/RESULTS.md"
    mkdir -p "$HOME/arkit_results/$CONFIG"
    for f in RESULTS.md results.json per_class.csv log.csv curves.png predictions.png model.pt; do cp "$RUN/$f" "$HOME/arkit_results/$CONFIG/"; done
    echo "copied to $HOME/arkit_results/$CONFIG" ;;
  *) sed -n '2,9p' "${BASH_SOURCE[0]}" ;;
esac
