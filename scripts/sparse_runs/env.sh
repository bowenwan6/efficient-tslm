# Settings shared by the Technique 4 run scripts in this folder (sourced by them, not run).
# Override any SPARSE_* variable in the environment before running a script.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
WORK=${SPARSE_WORK:-$HOME/sparse_runs}           # venv, model cache, logs, runs, results
PY=${SPARSE_PYTHON:-$WORK/venv/bin/python}
export HF_HOME=${HF_HOME:-$WORK/hf} TOKENIZERS_PARALLELISM=false
# Llama-3.2-1B from a public copy (no Hugging Face token needed), pinned to the revision of every earlier run
LLM_ID=unsloth/Llama-3.2-1B
LLM_REVISION=9535bd9b1d1dea6acafbdc4813b728796aeb28da
LLM=$(cat "$WORK/llm_path" 2>/dev/null)          # written by setup.sh model
DENSE_CFG=configs/train/sp_lora_p4_history.yaml
CHANNEL_CFG=configs/train/sp_lora_p4_history_channel.yaml
# G6: stages 3 and 4 (from the configs), 300 questions each, the same seeded choice in every evaluation.
# Batched (SDPA) evaluations use 4 questions of about 50k tokens at a time; an out-of-memory error
# retries at 1. The channel model answers one question at a time whatever this says.
EVAL_BATCH=${SPARSE_EVAL_BATCH:-4}
EV="--per-stage 300 --batch-size $EVAL_BATCH --closed-batch-size $EVAL_BATCH"
# Empty for real runs. A dry run on a laptop sets them in a file named by SPARSE_DRY_ENV
# (tiny model, toy data, short inputs); see README.md in this folder.
BENCH_ARGS="" TRAIN_EXTRA="" DATA_EXTRA="" GATE_ARGS=""
if [ -n "${SPARSE_DRY_ENV:-}" ]; then source "$SPARSE_DRY_ENV"; fi
mkdir -p "$WORK/logs" "$WORK/runs" "$WORK/results"
cd "$REPO" || exit 1
log() { echo "[$(basename "$0" .sh) $(date -u +%H:%M:%S)] $*" | tee -a "$WORK/logs/queue.log"; }
latest() { ls -d "$WORK"/runs/2*_"$1" 2>/dev/null | tail -1; }
ev() {  # ev <config> <checkpoint> <out dir> [evaluate.py options...]
  local cfg=$1 ck=$2 out=$3; shift 3
  # bf16_compute is a training switch; generation runs the LoRA branch in fp32, as in every earlier evaluation
  local base=(scripts/evaluate.py --config "$cfg" --checkpoint "$ck" --set model.llm_id="$LLM" model.bf16_compute=false)
  "$PY" "${base[@]}" $DATA_EXTRA $EV --out "$out" "$@" > "$out.log" 2>&1
  local rc=$?
  if [ $rc -ne 0 ] && grep -q OutOfMemoryError "$out.log"; then
    # left padding makes SDPA build a [batch, 1, n, n] mask: about 10 GB per 4 questions at 50k tokens
    log "eval $(basename "$out") out of memory at batch $EVAL_BATCH, again at batch 1"
    mv "$out.log" "$out.oom.log"
    "$PY" "${base[@]}" $DATA_EXTRA $EV --batch-size 1 --closed-batch-size 1 --out "$out" "$@" > "$out.log" 2>&1
    rc=$?
  fi
  log "eval $(basename "$(dirname "$out")")/$(basename "$out") rc=$rc"
  return $rc
}
