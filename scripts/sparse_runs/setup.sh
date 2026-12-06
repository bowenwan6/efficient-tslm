#!/usr/bin/env bash
# Environment, base model and data for the Technique 4 runs. CPU and network only; safe to re-run.
#   bash scripts/sparse_runs/setup.sh env     # Python 3.12 venv in $WORK/venv (or SPARSE_PYTHON), torch 2.9.1, the project
#   bash scripts/sparse_runs/setup.sh model   # Llama-3.2-1B (2.5 GB) into $HF_HOME
#   bash scripts/sparse_runs/setup.sh data    # EngineMT-QA (18.8 GB) into data/raw/enginemt, or a link to ENGINEMT_DIR
#   bash scripts/sparse_runs/setup.sh all
set -uo pipefail
source "$(dirname "$0")/env.sh"
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}   # cu126 for a driver older than 570
PINS=(torch==2.9.1 transformers==4.57.6 peft==0.21.2 liger-kernel==0.8.4)

setup_env() {
  if [ -z "${SPARSE_PYTHON:-}" ] && [ ! -x "$PY" ]; then
    log "venv $WORK/venv"
    if command -v uv >/dev/null; then
      uv venv -q --python 3.12 "$WORK/venv" || { log SETUP_FAILED venv; return 1; }
    else
      "${SPARSE_BASE_PYTHON:-python3}" -m venv "$WORK/venv" && "$PY" -m pip install -q --upgrade pip \
        || { log SETUP_FAILED venv; return 1; }
    fi
  fi
  "$PY" -c "import sys; assert sys.version_info >= (3, 10), sys.version" || { log "SETUP_FAILED python 3.10+ needed"; return 1; }
  if command -v uv >/dev/null; then
    INSTALL=(uv pip install -q --python "$PY")
  else
    INSTALL=("$PY" -m pip install -q)
  fi
  log "torch 2.9.1 from $TORCH_INDEX"
  "${INSTALL[@]}" torch==2.9.1 --index-url "$TORCH_INDEX" || { log SETUP_FAILED torch; return 1; }
  log "project + pinned libraries"
  if command -v uv >/dev/null; then
    "${INSTALL[@]}" -e ".[kernels,dev,flamingo]" "${PINS[@]}" --extra-index-url "$TORCH_INDEX" \
      --index-strategy unsafe-best-match || { log SETUP_FAILED project; return 1; }
  else
    "${INSTALL[@]}" -e ".[kernels,dev,flamingo]" "${PINS[@]}" --extra-index-url "$TORCH_INDEX" \
      || { log SETUP_FAILED project; return 1; }
  fi
  "$PY" - <<'PY' 2>&1 | tee -a "$WORK/logs/queue.log"
import shutil, torch, transformers, peft
print("torch", torch.__version__, "cuda", torch.version.cuda, "| transformers", transformers.__version__,
      "| peft", peft.__version__, "| C compiler:", shutil.which("gcc") or shutil.which("cc") or "NONE")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.0f} GiB, sm_{p.major}{p.minor}")
else:
    print("WARNING: CUDA is not available to this Python (driver too old for the torch build? see TORCH_INDEX)")
PY
  log "SETUP_ENV_DONE"
}

setup_model() {
  log "base model $LLM_ID@${LLM_REVISION:0:7}"
  "$PY" -c "from huggingface_hub import snapshot_download as s; print(s('$LLM_ID', revision='$LLM_REVISION'))" \
    > "$WORK/logs/model_download.log" 2>&1 || { log SETUP_FAILED model; return 1; }
  tail -1 "$WORK/logs/model_download.log" > "$WORK/llm_path"
  log "SETUP_MODEL_DONE $(cat "$WORK/llm_path")"
}

setup_data() {
  local d=data/raw/enginemt
  if [ -n "${SPARSE_SKIP_DOWNLOAD:-}" ]; then log "SETUP_DATA_DONE (download skipped: dry run)"; return 0; fi
  if [ -n "${ENGINEMT_DIR:-}" ] && [ ! -e "$d" ]; then
    mkdir -p data/raw && ln -s "$ENGINEMT_DIR" "$d" && log "EngineMT-QA: link to $ENGINEMT_DIR"
  fi
  log "EngineMT-QA (files already in $d are kept)"
  "$PY" scripts/download_enginemt.py --out "$d" > "$WORK/logs/data_download.log" 2>&1 || { log SETUP_FAILED data; return 1; }
  tail -3 "$WORK/logs/data_download.log" | tee -a "$WORK/logs/queue.log"
  log "SETUP_DATA_DONE"
}

case ${1:-} in
  env) setup_env ;;
  model) setup_model ;;
  data) setup_data ;;
  all) setup_env && setup_model && setup_data ;;
  *) echo "usage: setup.sh env|model|data|all"; exit 2 ;;
esac
