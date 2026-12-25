#!/bin/bash
# ARKitScenes dataset on Rutgers Amarel.
#   bash dataset_prep/arkit.sh setup              install a private Python environment in ~/miniforge3 (once)
#   bash dataset_prep/arkit.sh download [smoke]   download the videos (on a login node; safe to re-run, it resumes)
#   bash dataset_prep/arkit.sh build    [smoke]   submit the Slurm jobs that build and check the dataset
#   bash dataset_prep/arkit.sh status   [smoke]   progress
#   bash dataset_prep/arkit.sh save               copy the finished dataset to your backed-up home directory
# "smoke" = 5 videos in a separate folder, to test everything first.
# Optional settings: PARTITION=main  N_TRAIN=0  N_VAL=0 (0 = all)  STREAMS=6  TASKS=20  SCRATCH=/scratch/$USER
set -euo pipefail
export ARKIT_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ARKIT_PY="${ARKIT_PY:-$HOME/miniforge3/envs/arkit/bin/python}"
export PYTHONNOUSERSITE=1
SCRATCH="${SCRATCH:-/scratch/$USER}"
PARTITION="${PARTITION:-main}"
CMD="${1:-help}"; MODE="${2:-full}"

case "$MODE" in
  full)  export ARKIT_ROOT="$SCRATCH/arkit";       N_TRAIN="${N_TRAIN:-0}"; N_VAL="${N_VAL:-0}"; TASKS="${TASKS:-20}" ;;
  smoke) export ARKIT_ROOT="$SCRATCH/arkit_smoke"; N_TRAIN=3; N_VAL=2; TASKS=2 ;;
  *) echo "unknown mode '$MODE' (use: smoke, or nothing)"; exit 1 ;;
esac
need_env() { [ -x "$ARKIT_PY" ] || { echo "Python environment not found: run 'bash dataset_prep/arkit.sh setup' first"; exit 1; }; }

case "$CMD" in
  setup)
    if [ ! -x "$HOME/miniforge3/bin/conda" ]; then
      curl -fL -o "$HOME/miniforge.sh" https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
      bash "$HOME/miniforge.sh" -b -p "$HOME/miniforge3"
      rm "$HOME/miniforge.sh"
    fi
    [ -x "$ARKIT_PY" ] || "$HOME/miniforge3/bin/conda" create -y -n arkit python=3.11 pip
    # versions with wheels for old and new Linux releases (glibc 2.17+), so any Amarel node can run them
    "$ARKIT_PY" -m pip install --only-binary=:all: numpy==1.26.4 opencv-python-headless==4.10.0.84 pillow==10.4.0 matplotlib==3.9.2
    "$ARKIT_PY" "$ARKIT_CODE/arkit_dataset.py" --help > /dev/null && echo "SETUP OK: $ARKIT_PY"
    ;;
  download)
    need_env
    "$ARKIT_PY" -u "$ARKIT_CODE/arkit_dataset.py" plan --n-train "$N_TRAIN" --n-val "$N_VAL"
    "$ARKIT_PY" -u "$ARKIT_CODE/arkit_dataset.py" download --streams "${STREAMS:-6}"
    ;;
  build)
    need_env
    [ -f "$ARKIT_ROOT/manifest.csv" ] || { echo "nothing downloaded yet: run 'bash dataset_prep/arkit.sh download' first"; exit 1; }
    PARTS="$(sinfo -h -o %R | sort -u)"
    if ! grep -qx "$PARTITION" <<< "$PARTS"; then
      echo "partition '$PARTITION' not found. Available:"; echo "$PARTS"
      echo "choose one with: PARTITION=<name> bash dataset_prep/arkit.sh build ${2:-}"; exit 1
    fi
    LOGS="$ARKIT_ROOT/logs"; mkdir -p "$LOGS"
    B=$(sbatch --parsable --partition="$PARTITION" --array=0-$((TASKS - 1)) --cpus-per-task=4 --mem=12G --time=04:00:00 \
        --output="$LOGS/build_%A_%a.log" "$ARKIT_CODE/run.sbatch" build --num-tasks "$TASKS")
    B="${B%%;*}"
    M=$(sbatch --parsable --partition="$PARTITION" --dependency=afterany:"$B" --cpus-per-task=2 --mem=24G --time=03:00:00 \
        --output="$LOGS/merge_%j.log" "$ARKIT_CODE/run.sbatch" merge)
    M="${M%%;*}"
    echo "submitted: build array $B ($TASKS tasks), then merge + checks $M"
    echo "watch:   squeue -u $USER"
    echo "result:  $LOGS/merge_$M.log   (the last lines must include: DATASET READY)"
    ;;
  status)
    need_env
    "$ARKIT_PY" "$ARKIT_CODE/arkit_dataset.py" status
    squeue -u "$USER" || true
    grep -h "FAILED" "$ARKIT_ROOT"/logs/build_*.log 2>/dev/null | sort -u | tail -10 || true
    ;;
  save)
    [ -f "$ARKIT_ROOT/dataset/dataset_info.json" ] || { echo "the dataset is not finished: check 'bash dataset_prep/arkit.sh status'"; exit 1; }
    DEST="${DEST:-$HOME/arkit_dataset}"
    du -sh "$ARKIT_ROOT/dataset"
    mkdir -p "$DEST"
    rsync -a "$ARKIT_ROOT/dataset/" "$DEST/"
    # compare checksums of source and copy
    if [ -z "$(rsync -rcn --out-format=%n "$ARKIT_ROOT/dataset/" "$DEST/")" ]; then echo "SAVED and verified: $DEST"; else echo "copy does not match, run save again"; exit 1; fi
    ;;
  *) sed -n '2,9p' "${BASH_SOURCE[0]}" ;;
esac
