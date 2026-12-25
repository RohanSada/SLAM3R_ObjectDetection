#!/bin/bash
#SBATCH --job-name=arkit
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --requeue
#SBATCH --open-mode=append
# Generic job wrapper: runs arkit_dataset.py with the given arguments. Submitted by arkit.sh.
# --requeue: free-tier jobs can be killed by node owners; Slurm restarts them and finished videos are skipped.
set -uo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONNOUSERSITE=1

# temporary files go to the node's own disk, not to the shared /scratch
for d in "${SLURM_TMPDIR:-}" /mnt/scratch "${TMPDIR:-}" /tmp; do
  if [ -n "$d" ] && [ -d "$d" ] && [ -w "$d" ]; then BASE=$d; break; fi
done
ARKIT_TMP=$(mktemp -d "$BASE/arkit_${USER}_XXXXXX") || exit 1
export ARKIT_TMP
echo "$(date '+%F %T') job ${SLURM_JOB_ID:-?} task ${SLURM_ARRAY_TASK_ID:-0} on $(hostname): $*"

"$ARKIT_PY" -u "$ARKIT_CODE/arkit_dataset.py" "$@" &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null; rm -rf "$ARKIT_TMP"; exit 143' TERM INT
wait $PID
RC=$?
rm -rf "$ARKIT_TMP"
echo "$(date '+%F %T') finished with exit code $RC"
exit $RC
