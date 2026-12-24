#!/usr/bin/env bash
# Work queue for PREREGISTRATION_gate.md (work stealing via lock dirs). One worker per GPU:
#   CUDA_VISIBLE_DEVICES=0 nohup bash scripts/run_gate.sh g1 w0 > logs/gate_g1_w0.log 2>&1 &
# PHASE: g1 | g2search | g2final | g3 | g4. A lock is never removed automatically, so a failed run is not retried;
# failures are listed by `grep FAILED logs/gate_*_w*.log` and rerun only for infrastructure reasons (by hand).
cd "$(dirname "$0")/.."
phase=$1; w=$2
OODPY=${OODPY:-${PYTHON:-python}}
mkdir -p logs .locks_gate/$phase
$OODPY scripts/gate_jobs.py $phase > .locks_gate/$phase.$w.jobs || { echo "no job list for $phase"; exit 1; }
while read -r g t v s k; do
  mkdir ".locks_gate/$phase/${t}__${v}__${s}__${k}" 2>/dev/null || continue
  if [ "$g" = 4 ]; then bash scripts/gate4_job.sh $t $v $s < /dev/null; else bash scripts/gate_cp_job.sh $g $t $v $s $k < /dev/null; fi
done < .locks_gate/$phase.$w.jobs
echo "WORKER $w $phase DONE $(date)"
