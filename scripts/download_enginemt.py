#!/usr/bin/env python
"""Download EngineMT-QA from Hugging Face at a pinned revision (about 18.9 GB with the HDF5 file).

    python scripts/download_enginemt.py --out data/raw/enginemt
    python scripts/download_enginemt.py --out data/raw/enginemt --qa-only   # 57 MB, no signals
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download

from efficient_tslm.data.enginemt import FILES, REPO_ID, REVISION


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/raw/enginemt")
    ap.add_argument("--qa-only", action="store_true")
    ap.add_argument("--revision", default=REVISION)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if args.qa_only and name.endswith(".h5"):
            continue
        path = hf_hub_download(REPO_ID, name, repo_type="dataset", revision=args.revision, local_dir=out)
        size = Path(path).stat().st_size
        line = f"{name}: {size / 1e6:,.1f} MB"
        if size < 200e6:
            line += f", sha256 {hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]}"
        print(line)


if __name__ == "__main__":
    main()
