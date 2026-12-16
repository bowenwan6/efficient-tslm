"""Expose only the Hygon PyTorch, Triton, and FlashAttention distributions in the experiment venv."""
import importlib.metadata as metadata
from pathlib import Path
import subprocess

venv_python = "/opt/hpml-venv/bin/python3"
site = Path(subprocess.check_output(
    [venv_python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
    text=True,
).strip())
packages = metadata.packages_distributions()
triton_names = packages.get("triton", [])
if len(triton_names) != 1:
    raise RuntimeError(f"Expected one vendor Triton distribution, found {triton_names}")
constraints = []
for name in ("torch", triton_names[0], "flash_attn"):
    distribution = metadata.distribution(name)
    constraints.append(f"{name}=={distribution.version}")
    roots = {path.parts[0] for path in distribution.files if path.parts and path.parts[0] != ".."}
    for root in sorted(roots):
        source = Path(distribution.locate_file(root))
        (site / root).symlink_to(source, target_is_directory=source.is_dir())
Path("/tmp/hpml-constraints.txt").write_text("\n".join(constraints) + "\n")
