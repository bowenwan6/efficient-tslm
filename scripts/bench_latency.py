#!/usr/bin/env python
"""Q2 latency (planned for the week of Dec 6): encoder, prefill and decode time in SGLang.

The encoder runs in PyTorch; its projected embeddings go to an SGLang server as input
embeddings, so the encoder, prefill (time to first token) and decode (time per output token)
are timed separately for each format (bf16, W8A8, W4A16) on the L4.
"""

from __future__ import annotations

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--num-prompts", type=int, default=200)
    ap.parse_args()
    raise SystemExit("Not implemented yet: scheduled with the quantized models (milestone Dec 6).")


if __name__ == "__main__":
    main()
