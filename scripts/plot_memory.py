#!/usr/bin/env python
"""Plot peak reserved memory against input tokens from one or more memory_sweep CSVs.

    python scripts/plot_memory.py results/memory/*_t1_sweep.csv --out results/memory/t1_sweep.png
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

PAPER_TABLE11 = {"sim_N1_L10000": 29.5, "sim_N2_L10000": 93.3}  # OpenTSLM Table 11, SoftPrompt, Llama-3.2-1B
GPU_LINES = {"L4 24 GB": 24 * 1e9 / 2**30, "A100/H100 80 GB": 80 * 1e9 / 2**30, "H200 141 GB": 141 * 1e9 / 2**30}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+")
    ap.add_argument("--out", default="results/memory/memory.png")
    args = ap.parse_args()

    df = pd.concat([pd.read_csv(p) for p in args.csv], ignore_index=True)
    ok = df[df["status"] == "ok"]
    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    for run, g in ok.groupby("run", sort=False):
        g = g.sort_values("total_tokens")
        ax.plot(g["total_tokens"], g["peak_reserved_gib"], marker="o", ms=4, lw=1.6, label=run)
    for name, gib in GPU_LINES.items():
        ax.axhline(gib, color="0.6", lw=0.8)
        ax.text(ok["total_tokens"].min() if len(ok) else 1000, gib * 1.04, name, fontsize=7, color="0.35")
    for input_name, value in PAPER_TABLE11.items():
        rows = df[df["input"] == input_name]
        if len(rows):
            x = rows["total_tokens"].iloc[0]
            ax.plot([x], [value], marker="*", ms=11, color="black", ls="none")
            ax.annotate(f"paper {value}", (x, value), textcoords="offset points", xytext=(6, -10), fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("tokens per input (time series + text)")
    ax.set_ylabel("peak reserved GPU memory (GiB)")
    ax.grid(True, which="both", lw=0.3, color="0.85")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
