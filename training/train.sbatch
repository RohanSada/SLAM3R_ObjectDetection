#!/bin/bash
#SBATCH --job-name=3detr
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --signal=B:USR1@300
# One GPU training job. Submitted by train.sh. 5 minutes before the time limit (or when preempted) the script saves its
# progress and the job goes back into the queue; it continues where it stopped.
set -uo pipefail
export PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "$(date '+%F %T') job ${SLURM_JOB_ID:-?} on $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
"$TRAIN_PY" -u "$ARKIT_CODE/train_3detr.py" "$@" &
PID=$!
trap 'kill -USR1 $PID 2>/dev/null' USR1 TERM
wait $PID; RC=$?
while [ $RC -gt 128 ]; do                       # the signal interrupted "wait": wait again until the save is finished
  wait $PID; R=$?; [ $R -eq 127 ] && break; [ $R -eq $RC ] && ! kill -0 $PID 2>/dev/null && break; RC=$R
done
echo "$(date '+%F %T') exit code $RC"
if [ $RC -eq 99 ]; then
  echo "progress saved, returning to the queue"
  scontrol requeue "$SLURM_JOB_ID" || echo "could not requeue: run 'bash training/train.sh run' again to continue"
fi
exit $RC
