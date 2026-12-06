#!/usr/bin/env bash
# Every GPU experiment of this round, after setup.sh all. Start it once, inside tmux or with nohup:
#   bash scripts/sparse_runs/run_all.sh <gpu A> [gpu B]
# GPU A: G0-G3, the gate, then (gate passed) the channel arm of G5 and its two G6 evaluations.
# GPU B: the dense arm and its evaluation, as soon as the data is there; it needs nothing from the
# gate (the fallback plan needs a dense model too). With one GPU (B omitted or equal to A) everything
# runs one after the other on A.
A=$1; B2=${2:-$1}; source "$(dirname "$0")/env.sh"; S=$REPO/scripts/sparse_runs
[ -x "$PY" ] && [ -n "$LLM" ] || { echo "run setup.sh env and setup.sh model first"; exit 1; }
log "start: gpus $A and $B2, commit $(git rev-parse --short HEAD 2>/dev/null || echo unknown), work folder $WORK"
if [ "$A" = "$B2" ]; then
  bash "$S/setup.sh" data || { log RUN_FAILED data; exit 1; }
  bash "$S/gate.sh" "$A"
  bash "$S/arm.sh" "$A" dense
else
  bash "$S/gate.sh" "$A" & G=$!
  bash "$S/setup.sh" data || { log RUN_FAILED data; wait $G; exit 1; }
  bash "$S/arm.sh" "$B2" dense
  wait $G
fi
log "ALL_DONE"
