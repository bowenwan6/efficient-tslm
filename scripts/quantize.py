#!/usr/bin/env python
"""Technique 3 (planned for the week of Nov 29): quantize the fine-tuned LLM with llm-compressor.

Formats: W8A8 (one activation scale, or separate time-series and text scales) and W4A16.
The LoRA adapters are merged into the base weights first; the encoder and projector stay in
16-bit. Output is a compressed-tensors checkpoint that SGLang loads directly.
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--scheme", choices=["W8A8", "W4A16"], required=True)
    ap.add_argument("--out", required=True)
    ap.parse_args()
    raise SystemExit("Not implemented yet: scheduled after the fine-tuning runs (milestone Nov 29).")


if __name__ == "__main__":
    main()
