#!/usr/bin/env bash
# Read-only look at the machine before anything starts: GPUs and who uses them, driver, disk,
# memory, C compiler (Triton needs one for torch.compile), Python, uv, access to Hugging Face.
#   bash scripts/sparse_runs/preflight.sh
source "$(dirname "$0")/env.sh"
echo "work folder: $WORK"
echo "--- GPUs"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu,driver_version --format=csv
echo "--- processes on the GPUs (pick cards with none)"
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name,used_memory --format=csv
nvidia-smi --query-gpu=index,uuid --format=csv,noheader
echo "--- disk (needs about 30 GB free: data 18.8 GB, model 2.5 GB, venv about 7 GB)"
df -h "$(dirname "$WORK")" "$REPO" | awk '!seen[$0]++'
echo "--- CPU and memory"; nproc; free -g 2>/dev/null | head -2
echo "--- C compiler"; command -v gcc || command -v cc || echo "NONE: install gcc (or set CC) before G0"
echo "--- Python"; command -v python3 && python3 --version; command -v uv && uv --version
[ -x "$PY" ] && "$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "--- Hugging Face"; curl -sS -m 10 -o /dev/null -w "%{http_code}\n" "${HF_ENDPOINT:-https://huggingface.co}/api/models/$LLM_ID" \
  || echo "no access: set HF_ENDPOINT to a mirror or copy the files (README.md)"
echo "--- tmux"; command -v tmux || echo "no tmux: use nohup (README.md)"
