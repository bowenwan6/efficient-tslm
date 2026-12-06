#!/usr/bin/env bash
# Pack the small result files (logs, CSVs, JSON, predictions, training logs) with SHA256SUMS into
# one archive to send back. No checkpoints, weights or data: those stay on the machine.
#   bash scripts/sparse_runs/pack.sh
source "$(dirname "$0")/env.sh"; set -euo pipefail
"$PY" - > "$WORK/logs/versions.txt" <<'PY'
import importlib.metadata as m, platform, torch
print("python", platform.python_version(), "| torch", torch.__version__, "cuda", torch.version.cuda)
for name in ("transformers", "peft", "liger-kernel", "triton"):
    try: print(name, m.version(name))
    except m.PackageNotFoundError: pass
PY
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv >> "$WORK/logs/versions.txt" 2>&1 || true
git -C "$REPO" rev-parse HEAD >> "$WORK/logs/versions.txt" 2>/dev/null || true
cd "$WORK"
STAMP=$(date -u +%Y%m%d-%H%M)
find logs results runs -type f ! -name "checkpoint*.pt" ! -name "*.safetensors" -size -200M | sort > pack_list.txt
if command -v sha256sum >/dev/null; then xargs sha256sum < pack_list.txt > SHA256SUMS; else xargs shasum -a 256 < pack_list.txt > SHA256SUMS; fi
tar -czf "sparse_results_$STAMP.tar.gz" -T pack_list.txt SHA256SUMS
echo "$(wc -l < pack_list.txt) files -> $WORK/sparse_results_$STAMP.tar.gz ($(du -h "sparse_results_$STAMP.tar.gz" | cut -f1))"
