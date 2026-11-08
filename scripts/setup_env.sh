#!/usr/bin/env bash
# Install the project on a GPU machine and check that CUDA and the gated Llama weights work.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m pip install --upgrade pip
python -m pip install -e ".[kernels,dev]"

python - <<'PY'
import torch, transformers, peft
print("torch", torch.__version__, "cuda", torch.version.cuda, "| transformers", transformers.__version__, "| peft", peft.__version__)
assert torch.cuda.is_available(), "CUDA is not available"
p = torch.cuda.get_device_properties(0)
print(f"GPU: {p.name}, {p.total_memory / 2**30:.0f} GiB, count {torch.cuda.device_count()}")
PY

python - <<'PY' || { echo "Llama-3.2-1B is gated: accept the license on huggingface.co/meta-llama/Llama-3.2-1B, then run 'hf auth login' (older versions: huggingface-cli login)."; exit 1; }
from huggingface_hub import hf_hub_download
hf_hub_download("meta-llama/Llama-3.2-1B", "config.json")
print("Llama-3.2-1B access: ok")
PY
