#!/usr/bin/env python
"""Draw the README figures (charts of measured results), each in a light and a dark version.
The diagrams in assets/diagrams are drawn by scripts/readme_diagrams.py.

    python scripts/readme_figures.py --results results/2026-11-08_h200

Writes
    <results>/figures/memory_10cycle_{light,dark}.png    peak memory on a 10-cycle input, one change at a time
    <results>/figures/memory_vs_tokens_{light,dark}.png  peak memory against tokens per input
    <results>/figures/accuracy_effects_{light,dark}.png  paired accuracy differences with 95% intervals
    <signal-results>/figures/token_change_{light,dark}.png  how much the tokens depend on the input, over training
    <signal-results>/figures/series_swap_{light,dark}.png   score lost when only the series is replaced
    <flow-results>/figures/attention_flow_{light,dark}.png     attention to the series tokens and the answer probe, per layer
    <flow-results>/figures/position_ablation_{light,dark}.png  token change with the position embedding started small
    <results>/figures/memory_window_{light,dark}.png     peak memory on one engine window, one change at a time
    <sparse-results>/figures/sparse_speedup_{light,dark}.png   channel mask against dense attention, H200 and A100
    <long-results>/figures/fix1_bypass_{light,dark}.png  released encoder against the level bypass, 8 epochs, seeds 0 and 1
    <ladder-results>/figures/ladder_3090_{light,dark}.png  peak memory at batch 8 on an RTX 3090, one optimization at a time
    <intervals-results>/figures/harm_intervals_{light,dark}.png  one-epoch accuracy change against r0, with 95% intervals
    <final-results>/figures/r6_final_{light,dark}.png    the converged r6 model: accuracy by epoch and with the series hidden

    python scripts/readme_figures.py --only memory_window,sparse_speedup,fix1_bypass

draws only the named figures.

Memory values come from the memory_sweep CSVs in <results>/memory; when a run and an input were
measured more than once, the latest CSV wins. Accuracy differences are paired over the same test
questions, with a bootstrap over questions (10,000 resamples, fixed seeds). The colors were
checked for color-vision deficiencies against GitHub's light and dark page colors.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, PathPatch  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402
from rouge_score import rouge_scorer  # noqa: E402

from efficient_tslm.eval.metrics import parse_options  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WIDTH = 8.8  # inches, drawn for about 100 page pixels per inch and saved at twice that
PX = 0.72  # points per page pixel
L4_GIB = 24e9 / 2**30  # an L4 has 24 GB
TEN_CYCLE = 50_217  # tokens in a 10-cycle EngineMT history at 4 samples per token


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    ink: str
    ink2: str
    grid: str
    axis: str
    track: str
    accent: str
    neutral: str
    ramp: tuple[str, ...]  # released code -> all changes, an ordinal ramp of one hue
    lane: str
    lane_edge: str
    box_edge: str
    tag_fill: str
    tag_ink: str
    accent2: str  # a second series beside the accent (orange; direct labels carry the identity too)


LIGHT = Theme(
    name="light", surface="#ffffff", ink="#1f2328", ink2="#59636e", grid="#eaeef2",
    axis="#d1d9e0", track="#eff2f5", accent="#2a78d6", neutral="#8c959f",
    ramp=("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"),
    lane="#f6f8fa", lane_edge="#d1d9e0", box_edge="#818b98", tag_fill="#eaf2fc", tag_ink="#1c5cab",
    accent2="#f47230",
)
DARK = Theme(
    name="dark", surface="#0d1117", ink="#f0f6fc", ink2="#9198a1", grid="#1f242c",
    axis="#3d444d", track="#161b22", accent="#3987e5", neutral="#6e7681",
    ramp=("#184f95", "#256abf", "#3987e5", "#6da7ec", "#9ec5f4"),
    lane="#151b23", lane_edge="#3d444d", box_edge="#656c76", tag_fill="#122440", tag_ink="#9ec5f4",
    accent2="#e76624",
)


# --------------------------------------------------------------------------- drawing helpers


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"],  # later ones fill missing glyphs
            "font.size": 9.5,
            "axes.unicode_minus": True,
        }
    )


def _figure(height: float, theme: Theme):
    fig = plt.figure(figsize=(WIDTH, height), dpi=100)
    fig.patch.set_facecolor(theme.surface)
    return fig


def _axes(fig, theme: Theme, left: float, bottom: float, width: float, top: float):
    """Axes placed in inches: left and bottom margins, plot width, top margin."""
    fw, fh = fig.get_size_inches()
    ax = fig.add_axes((left / fw, bottom / fh, width / fw, 1 - (bottom + top) / fh))
    ax.set_facecolor(theme.surface)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.axis)
        ax.spines[side].set_linewidth(PX)
    ax.tick_params(colors=theme.ink2, labelsize=8.5, length=0, pad=6)
    return ax


def _title(fig, theme: Theme, title: str, subtitle: str) -> None:
    fw, fh = fig.get_size_inches()
    fig.text(0.25 / fw, 1 - 0.2 / fh, title, ha="left", va="top", fontsize=11.5,
             fontweight="bold", color=theme.ink)
    fig.text(0.25 / fw, 1 - 0.46 / fh, subtitle, ha="left", va="top", fontsize=9,
             color=theme.ink2, linespacing=1.4)


def _mask(theme: Theme) -> dict:
    """Text background in the page color, so a reference line never runs through a label."""
    return dict(boxstyle="square,pad=0.12", facecolor=theme.surface, edgecolor="none")


def _signed(value: float) -> str:
    return f"{value:+.1f}".replace("-", "\u2212")


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}")


def _bar(ax, y: float, length: float, color: str, thick_px: float = 16, radius_px: float = 4,
         zorder: float = 3) -> None:
    """A horizontal bar from x = 0: square at the baseline, rounded at the data end."""
    box = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    page = ax.figure.dpi / 100
    per_x = (x1 - x0) / box.width * page
    per_y = abs(y1 - y0) / box.height * page
    half = thick_px / 2 * per_y
    rx, ry = min(radius_px * per_x, length / 2), radius_px * per_y
    lo, hi = y - half, y + half
    verts = [(0, lo), (length - rx, lo), (length, lo), (length, lo + ry), (length, hi - ry),
             (length, hi), (length - rx, hi), (0, hi), (0, lo)]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO,
             MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", zorder=zorder))


# --------------------------------------------------------------------------- memory


def load_memory(results: Path) -> tuple[pd.DataFrame, float]:
    """All Technique 1 memory measurements, and the usable memory of the GPU they ran on."""
    frames, gpu_gib = [], None
    for path in sorted((results / "memory").glob("*_t1_*.csv")):
        if path.name.endswith(".errors.csv") or "parity" in path.name:
            continue
        frame = pd.read_csv(path)
        frame["source"] = path.name
        frames.append(frame)
        env = path.with_name(path.name.replace(".csv", ".env.json"))
        if gpu_gib is None and env.exists():
            gpu_gib = float(json.loads(env.read_text())["env"]["gpu_memory_gib"])
    mem = pd.concat(frames, ignore_index=True)
    mem["expandable"] = mem["alloc_conf"].fillna("").astype(str).str.contains("expandable_segments:True")
    return mem, gpu_gib


def measured(mem: pd.DataFrame, run: str, tokens: int, expandable: bool = False):
    """(status, row) of the latest measurement. A run that already ran out of memory on a
    shorter input counts as out of memory."""
    rows = mem[(mem["run"] == run) & (mem["total_tokens"] == tokens) & (mem["expandable"] == expandable)]
    if len(rows):
        row = rows.sort_values("source").iloc[-1]
        return str(row["status"]), row
    shorter = mem[(mem["run"] == run) & (mem["status"] == "oom") & (mem["total_tokens"] < tokens)]
    if len(shorter):
        return "oom", None
    raise KeyError(f"{run} was not measured at {tokens} tokens")


def series(mem: pd.DataFrame, run: str) -> pd.DataFrame:
    rows = mem[(mem["run"] == run) & ~mem["expandable"]].sort_values("source")
    return rows.groupby("total_tokens").tail(1).sort_values("total_tokens")


LADDER = (
    ("Released OpenTSLM code", "released", False),
    ("+ SDPA attention", "sdpa", False),
    ("+ loss on answer tokens only", "sdpa_answer_logits", False),
    ("+ gradient checkpointing", "sdpa_answer_logits_ckpt", False),
    ("+ bf16 LoRA compute", "bf16_lora", False),
    ("+ encoder checkpointing", "bf16_lora_enc_ckpt", False),
    ("+ tiled MLP, 4,096-token chunks", "bf16_lora_enc_ckpt_tiled_mlp", False),
    ("+ expandable_segments allocator", "bf16_lora_enc_ckpt_tiled_mlp", True),
)


def fig_memory_10cycle(mem: pd.DataFrame, gpu_gib: float, theme: Theme, out: Path) -> None:
    rows = [(label, *measured(mem, run, TEN_CYCLE, exp)) for label, run, exp in LADDER]
    final = float(rows[-1][2]["peak_reserved_gib"])
    _memory_ladder(rows, gpu_gib, theme, out,
                   f"10-cycle engine history (50,217 tokens): from out of memory to {final:.1f} GiB",
                   "s / step", lambda ms: f"{ms / 1000:.1f}")


WINDOW = 5_666  # tokens in one EngineMT window at 4 samples per token
WINDOW_LADDER = (
    ("Released OpenTSLM code", "released", False),
    ("+ SDPA attention", "sdpa", False),
    ("+ loss on answer tokens only", "sdpa_answer_logits", False),
    ("+ gradient checkpointing", "sdpa_answer_logits_ckpt", False),
    ("+ bf16 LoRA, encoder ckpt., tiled MLP", "bf16_lora_enc_ckpt_tiled_mlp", False),
)


def fig_memory_window(mem: pd.DataFrame, gpu_gib: float, theme: Theme, out: Path) -> None:
    rows = [(label, *measured(mem, run, WINDOW, exp)) for label, run, exp in WINDOW_LADDER]
    gib = [float(r[2]["peak_reserved_gib"]) for r in rows]
    _memory_ladder(rows, gpu_gib, theme, out,
                   f"One engine window ({WINDOW:,} tokens): {gib[0]:.1f} → {gib[3]:.1f} GiB with three "
                   f"changes, {gib[-1]:.1f} GiB with all",
                   "ms / step", lambda ms: f"{ms:.0f}")


def _memory_ladder(rows: list, gpu_gib: float, theme: Theme, out: Path, title: str, step_label: str,
                   step_text) -> None:
    n, row_h, top, bottom = len(rows), 0.36, 1.2, 0.55
    fig = _figure(top + bottom + row_h * n, theme)
    ax = _axes(fig, theme, left=2.45, bottom=bottom, width=5.45, top=top)
    xmax = 20 * np.ceil(gpu_gib / 20)
    ax.set_xlim(0, xmax)
    ax.set_ylim(n - 0.5, -0.5)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks(np.arange(0, xmax + 1, 20))
    ax.grid(axis="x", color=theme.grid, lw=PX)
    ax.set_axisbelow(True)
    ax.set_yticks(range(n), [r[0] for r in rows])
    ax.tick_params(axis="y", labelsize=9.5, labelcolor=theme.ink, pad=10)
    ax.set_xlabel("peak reserved GPU memory (GiB)", color=theme.ink2, fontsize=8.5, labelpad=7)

    over = blended_transform_factory(ax.transData, ax.transAxes)
    for x, name, ha in ((L4_GIB, "L4, 24 GB", "center"), (gpu_gib, "H200, 141 GB", "right")):
        ax.axvline(x, color=theme.ink2, lw=PX, zorder=2.5)
        ax.text(x, 1.02, name, transform=over, ha=ha, va="bottom", fontsize=8.5, color=theme.ink2)
    side = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(1.035, 1.02, step_label, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5,
            color=theme.ink2)

    for i, (_, status, row) in enumerate(rows):
        if status != "ok":
            _bar(ax, i, gpu_gib, theme.track, zorder=2)
            ax.text((L4_GIB + gpu_gib) / 2, i, "out of memory", ha="center", va="center", fontsize=8.5,
                    color=theme.ink2, zorder=4)
            ax.text(1.035, i, "–", transform=side, ha="left", va="center", fontsize=9, color=theme.ink2)
            continue
        gib, last = float(row["peak_reserved_gib"]), i == n - 1
        _bar(ax, i, gib, theme.accent)
        label = f"{gib:.1f} GiB" if last else f"{gib:.1f}"
        weight = "bold" if last else "normal"
        if gib > 0.3 * xmax:  # long bar: the value fits inside
            ax.text(gib - 2.5, i, label, ha="right", va="center", fontsize=9, color="#ffffff",
                    fontweight=weight, zorder=4)
        else:
            ax.text(gib + 1.8, i, label, ha="left", va="center", fontsize=9, color=theme.ink,
                    fontweight=weight, zorder=4, bbox=_mask(theme))
        ax.text(1.035, i, step_text(float(row["step_ms"])), transform=side, ha="left", va="center",
                fontsize=9, color=theme.ink2)

    _title(fig, theme, title,
           "Peak GPU memory of one training step, OpenTSLM-SoftPrompt with Llama-3.2-1B and LoRA, batch 1, "
           "one H200.\nEach row adds one change to the row above.")
    _save(fig, out)


SERIES = (
    ("Released code", "released"),
    ("+ SDPA attention", "sdpa"),
    ("+ loss on answer tokens only", "sdpa_answer_logits"),
    ("+ gradient checkpointing", "sdpa_answer_logits_ckpt"),
    ("+ bf16 LoRA, encoder checkpointing, tiled MLP", "bf16_lora_enc_ckpt_tiled_mlp"),
)


def fig_memory_vs_tokens(mem: pd.DataFrame, gpu_gib: float, theme: Theme, out: Path) -> None:
    fig = _figure(5.0, theme)
    ax = _axes(fig, theme, left=0.75, bottom=0.62, width=7.35, top=1.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(1_400, 66_000)
    ax.set_ylim(2, 200)
    xt, yt = [2_000, 5_000, 10_000, 20_000, 50_000], [2, 5, 10, 20, 50, 100]
    ax.set_xticks(xt, [f"{x // 1000}K" for x in xt])
    ax.set_yticks(yt, [str(y) for y in yt])
    ax.minorticks_off()
    ax.grid(color=theme.grid, lw=PX)
    ax.set_axisbelow(True)
    ax.set_xlabel("tokens per input (time series + text)", color=theme.ink2, fontsize=8.5, labelpad=7)
    ax.set_ylabel("peak reserved GPU memory (GiB)", color=theme.ink2, fontsize=8.5, labelpad=7)

    for y, name in ((L4_GIB, "L4, 24 GB"), (gpu_gib, "H200, 141 GB")):
        ax.axhline(y, color=theme.ink2, lw=PX, zorder=1.5)
        ax.text(1_480, y * 1.06, name, ha="left", va="bottom", fontsize=8.5, color=theme.ink2)
    for x, name in ((5_666, "one window"), (TEN_CYCLE, "10-cycle history")):
        ax.axvline(x, color=theme.axis, lw=PX, zorder=1)
        ax.text(x / 1.04, 2.12, name, ha="right", va="bottom", fontsize=8.5, color=theme.ink2)

    handles = []
    for i, (label, run) in enumerate(SERIES):
        color, rows = theme.ramp[i], series(mem, run)
        ok, oom = rows[rows["status"] == "ok"], rows[rows["status"] == "oom"]
        marker = dict(marker="o", ms=10 * PX, mfc=color, mec=theme.surface, mew=2 * PX)
        ax.plot(ok["total_tokens"], ok["peak_reserved_gib"], color=color, lw=2 * PX,
                solid_capstyle="round", solid_joinstyle="round", zorder=3 + i, **marker)
        if len(oom):
            ax.plot([oom["total_tokens"].min()], [gpu_gib * 1.22], ls="none", marker="x", ms=9 * PX,
                    mew=2 * PX, color=color, zorder=9)
        end = ok.iloc[-1]
        ax.annotate(f"{end['peak_reserved_gib']:.1f}", (end["total_tokens"], end["peak_reserved_gib"]),
                    xytext=(8, 0), textcoords="offset points", ha="left", va="center", fontsize=8.5,
                    color=theme.ink2, zorder=10, bbox=_mask(theme))
        handles.append(Line2D([], [], color=color, lw=2 * PX, marker="o", ms=8 * PX, mfc=color, mec=color,
                              label=label))
    handles.append(Line2D([], [], ls="none", marker="x", ms=9 * PX, mew=2 * PX, color=theme.ink2,
                          label="out of memory"))
    ncol, fw, fh = 3, *fig.get_size_inches()
    rows_n = -(-len(handles) // ncol)
    handles = [handles[r * ncol + c] for c in range(ncol) for r in range(rows_n) if r * ncol + c < len(handles)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.2 / fw, 1 - 0.98 / fh), ncol=ncol,
               frameon=False, fontsize=8.8, labelcolor=theme.ink, handlelength=1.8,
               columnspacing=1.8, handletextpad=0.6, borderaxespad=0)
    _title(fig, theme, "Peak memory against input length",
           "EngineMT-shaped inputs (33 channels, 4 samples per token), batch 1, one H200. "
           "Each line adds one change to the line before.")
    _save(fig, out)


# --------------------------------------------------------------------------- sparse attention


def _half_up(value: float, places: int) -> str:
    """Round half up, as the tables in the results READMEs do (0.4875 -> 0.488)."""
    from decimal import ROUND_HALF_UP, Decimal

    return str(Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP))


def load_sparse(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kernel speed-up of the channel mask against SDPA, and step speed-up against dense, by tokens."""
    kernel = pd.read_csv(sorted((folder / "kernel").glob("*_sparse_kernel.csv"))[-1])
    kernel = kernel[(kernel["variant"] == "flex_channel") & (kernel["status"] == "ok")]
    kernel = kernel[["tokens", "speedup_fwd_bwd_vs_sdpa"]].rename(columns={"speedup_fwd_bwd_vs_sdpa": "speedup"})
    steps = pd.read_csv(sorted((folder / "steps").glob("*_steps.csv"))[-1])
    steps = steps[steps["status"] == "ok"].pivot_table(index="total_tokens", columns="run", values="step_ms")
    steps = pd.DataFrame({"tokens": steps.index, "speedup": (steps["dense"] / steps["channel"]).to_numpy()})
    return kernel.sort_values("tokens"), steps.sort_values("tokens")


def fig_sparse_speedup(h200: Path, a100: Path, theme: Theme, out: Path) -> None:
    runs = (("H200", load_sparse(h200), theme.accent, "o"), ("A100", load_sparse(a100), theme.accent2, "s"))
    fig = _figure(4.1, theme)
    fw, fh = fig.get_size_inches()
    panels = (
        ("Attention kernel, forward + backward", "channel mask against SDPA (flash)", 0, 3.0,
         "gate set before the runs: 3×"),
        ("Whole training step", "channel mask against dense, same model and memory switches", 1, 1.8,
         "rule set before the runs: 1.8×"),
    )
    left0, panel, gap = 0.7, 3.15, 1.2
    for pi, (title, sub, which, rule, rule_text) in enumerate(panels):
        left = left0 + pi * (panel + gap)
        ax = _axes(fig, theme, left=left, bottom=0.6, width=panel, top=1.45)
        ax.set_xlim(0, 58)
        ax.set_ylim(0, 3.3)
        ax.set_xticks([10, 20, 30, 40, 50], ["10K", "20K", "30K", "40K", "50K"])
        ax.set_yticks([0, 1, 2, 3], ["0", "1×", "2×", "3×"])
        ax.grid(axis="y", color=theme.grid, lw=PX)
        ax.set_axisbelow(True)
        ax.set_xlabel("tokens per input", color=theme.ink2, fontsize=8.5, labelpad=6)
        ax.axhline(1.0, color=theme.ink2, lw=PX, zorder=1.5)
        ax.text(1.2, 1.04, "dense attention", ha="left", va="bottom", fontsize=8, color=theme.ink2,
                bbox=_mask(theme))
        ax.axhline(rule, color=theme.ink2, lw=PX, ls=(0, (4, 3)), zorder=1.5)
        ax.text(1.2, rule + 0.04, rule_text, ha="left", va="bottom", fontsize=8, color=theme.ink2,
                bbox=_mask(theme))
        fig.text(left / fw, 1 - 0.98 / fh, title, ha="left", va="bottom", fontsize=9.5, fontweight="bold",
                 color=theme.ink)
        fig.text(left / fw, 1 - 1.0 / fh, sub, ha="left", va="top", fontsize=8.5, color=theme.ink2)
        for name, frames, color, marker in runs:
            frame = frames[which]
            x, y = frame["tokens"].to_numpy() / 1000, frame["speedup"].to_numpy()
            ax.plot(x, y, color=color, lw=2 * PX, solid_capstyle="round", zorder=3, marker=marker,
                    ms=9 * PX, mfc=color, mec=theme.surface, mew=1.5 * PX)
            ax.annotate(f"{name} {_half_up(y[-1], 2)}×", (x[-1], y[-1]), xytext=(7, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=8.5, color=theme.ink, zorder=10, bbox=_mask(theme))
    _title(fig, theme, "Channel block-sparse attention pays off only on long inputs",
           "Stage-3 prompts over a 10-cycle history, Llama-3.2-1B shape, bf16, batch 1. The mask keeps 21.7%, "
           "8.6%, 5.9% and 5.2% of the 128 × 128 blocks.")
    _save(fig, out)


# --------------------------------------------------------------------------- fix 1 on computed questions

FIX1_SEEDS = (  # label, released run, bypass run; 8 epochs each, in results/2026-12-09_long_runs
    ("seed 0", "llama_released_seed0_e8", "llama_bypass_seed0_e8"),
    ("seed 1", "llama_released_seed1_e8", "llama_bypass_seed1_e8"),
)
FIX1_PANELS = (  # title, what is measured, metric index, reference value, reference label
    ("Answers right", "accuracy on all test questions", 0, 0.279, "chance\n0.279"),
    ("Follows a shift never seen in training", "the asked channel is moved further than in\ntraining; "
     "share of answers that move with it", 1, 0.45, "pass line\n0.45"),
    ("Relies on the asked channel", "accuracy lost when only that channel\nis masked", 2, 0.10, "reads\n0.10"),
)


def _computed_metrics(run: Path) -> tuple[float, float, float]:
    """Accuracy, far shift followed, and the accuracy lost when only the asked channels are masked."""
    summary = json.loads((run / "metrics.json").read_text())["summary"]
    rows = [json.loads(line) for line in (run / "attention_rows.jsonl").read_text().splitlines() if line]
    drop = (sum(r["correct"] for r in rows) - sum(r["correct_asked_series_masked"] for r in rows)) / len(rows)
    return (float(summary["own"]["pooled"]["accuracy"]), float(summary["far"]["pooled"]["follows_new_series"]),
            drop)


def _vbar(ax, x: float, width: float, height: float, color: str, radius_px: float = 4, zorder: float = 3) -> None:
    """A vertical bar from y = 0: square at the baseline, rounded at the data end."""
    box = ax.get_window_extent()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    page = ax.figure.dpi / 100
    per_x = (x1 - x0) / box.width * page
    per_y = abs(y1 - y0) / box.height * page
    rx, ry = min(radius_px * per_x, width / 2), min(radius_px * per_y, height / 2)
    lo, hi = x - width / 2, x + width / 2
    verts = [(lo, 0), (lo, height - ry), (lo, height), (lo + rx, height), (hi - rx, height), (hi, height),
             (hi, height - ry), (hi, 0), (lo, 0)]
    codes = [MplPath.MOVETO, MplPath.LINETO, MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO,
             MplPath.CURVE3, MplPath.CURVE3, MplPath.LINETO, MplPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", zorder=zorder))


def fig_fix1_bypass(long_runs: Path, theme: Theme, out: Path) -> None:
    """The released encoder against the level bypass, 8 epochs, both seeds: one panel per question."""
    data = [(label, _computed_metrics(long_runs / a), _computed_metrics(long_runs / b)) for label, a, b in FIX1_SEEDS]
    fig = _figure(4.9, theme)
    fw, fh = fig.get_size_inches()
    left0, panel, gap, top, bottom = 0.55, 2.2, 0.6, 2.2, 0.78
    bar, half = 0.34, 0.19  # bar width and the distance of each bar from its group's centre
    colors = (theme.neutral, theme.accent2)
    for pi, (title, sub, which, ref, ref_text) in enumerate(FIX1_PANELS):
        left = left0 + pi * (panel + gap)
        ax = _axes(fig, theme, left=left, bottom=bottom, width=panel, top=top)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(0, 1.2)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"] if pi == 0 else [])
        ax.set_xticks([0, 1], [label for label, _, _ in data])
        ax.tick_params(axis="x", labelsize=9, labelcolor=theme.ink)
        ax.grid(axis="y", color=theme.grid, lw=PX)
        ax.set_axisbelow(True)
        if pi:
            ax.spines["left"].set_visible(False)
        per_in = 1.2 / (fh - top - bottom)  # data units per inch on the y axis
        ax.axhline(ref, color=theme.ink2, lw=PX, ls=(0, (4, 3)), zorder=1.5)
        ax.annotate(ref_text, (1, ref), xycoords=("axes fraction", "data"), xytext=(5, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=7.6, color=theme.ink2, linespacing=1.15)
        fig.text(left / fw, 1 - 1.5 / fh, title, ha="left", va="bottom", fontsize=9.5, fontweight="bold",
                 color=theme.ink)
        fig.text(left / fw, 1 - 1.56 / fh, sub, ha="left", va="top", fontsize=8.2, color=theme.ink2,
                 linespacing=1.35)
        for gi, (_, released, bypass) in enumerate(data):
            a, b = released[which], bypass[which]
            for value, color, x in ((a, colors[0], gi - half), (b, colors[1], gi + half)):
                _vbar(ax, x, bar, value, color)
                ax.annotate(_half_up(value, 3), (x, value), xytext=(0, 3), textcoords="offset points", ha="center",
                            va="bottom", fontsize=8, color=theme.ink, zorder=5)
            yb = max(a, b) + 0.24 * per_in  # bracket above the taller label
            tick = 0.05 * per_in
            ax.plot([gi - half, gi - half, gi + half, gi + half], [yb - tick, yb, yb, yb - tick], color=theme.ink2,
                    lw=PX, solid_joinstyle="miter", zorder=4)
            ax.text(gi, yb + 0.04 * per_in, _signed_diff(b - a), ha="center", va="bottom", fontsize=8.2,
                    fontweight="bold", color=theme.ink, zorder=5)
    handles = [Patch(facecolor=colors[0], edgecolor="none", label="encoder as released"),
               Patch(facecolor=colors[1], edgecolor="none", label="+ level bypass (fix 1)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.25 / fw, 1 - 0.98 / fh), ncol=2, frameon=False,
               fontsize=8.8, labelcolor=theme.ink, handlelength=1.1, handleheight=1.1, handletextpad=0.5,
               columnspacing=1.6, borderaxespad=0)
    _title(fig, theme, "Fix 1: the same model trained with and without the level bypass",
           "Llama-3.2-1B with LoRA, 8 epochs on computed questions; 3,362 test questions from engines not seen "
           "in training.\nEach pair of runs shares its seed, data and steps: only the bypass differs.")
    fig.text(0.25 / fw, 0.12 / fh,
             "By the rules set before the runs only seed 0 counts: seed 1's released run neither reads the asked "
             "channel nor has converged.\nNo run passed the convergence check. Numbers: results/2026-12-09_long_runs.",
             ha="left", va="bottom", fontsize=8, color=theme.ink2, linespacing=1.4)
    _save(fig, out)


def _signed_diff(value: float) -> str:
    return ("+" if value >= 0 else "\u2212") + _half_up(abs(value), 2)


# --------------------------------------------------------------------------- 24 GB GPUs and the final model

RTX3090_GIB = 23.6  # total memory PyTorch reports for the RTX 3090 in the ladder's run records
LADDER_3090 = (  # rung in ladder.csv, label
    (0, "r0 · no optimization"),
    (1, "r1 · + SDPA attention"),
    (2, "r2 · + answer-only logits"),
    (3, "r3 · + gradient checkpointing"),
    (4, "r4 · + bf16 LoRA compute"),
    (5, "r5 · + encoder checkpointing"),
    (6, "r6 · + tiled MLP"),
)


def fig_ladder_3090(ladder: Path, theme: Theme, out: Path) -> None:
    """Peak memory at the target batch on one RTX 3090, adding one optimization per row."""
    table = pd.read_csv(ladder / "ladder.csv").set_index("rung")
    n, row_h, top, bottom = len(LADDER_3090), 0.36, 1.2, 0.55
    fig = _figure(top + bottom + row_h * n, theme)
    ax = _axes(fig, theme, left=2.45, bottom=bottom, width=5.45, top=top)
    xmax = 25.0
    ax.set_xlim(0, xmax)
    ax.set_ylim(n - 0.5, -0.5)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks(np.arange(0, xmax + 1, 5))
    ax.grid(axis="x", color=theme.grid, lw=PX)
    ax.set_axisbelow(True)
    ax.set_yticks(range(n), [label for _, label in LADDER_3090])
    ax.tick_params(axis="y", labelsize=9.5, labelcolor=theme.ink, pad=10)
    ax.set_xlabel("peak reserved GPU memory (GiB)", color=theme.ink2, fontsize=8.5, labelpad=7)
    over = blended_transform_factory(ax.transData, ax.transAxes)
    ax.axvline(RTX3090_GIB, color=theme.ink2, lw=PX, zorder=2.5)
    ax.text(RTX3090_GIB, 1.02, "RTX 3090, 24 GB", transform=over, ha="right", va="bottom", fontsize=8.5,
            color=theme.ink2)
    side = blended_transform_factory(ax.transAxes, ax.transData)
    ax.text(1.035, 1.02, "samples / s", transform=ax.transAxes, ha="left", va="bottom", fontsize=8.5,
            color=theme.ink2)
    for i, (rung, _) in enumerate(LADDER_3090):
        row = table.loc[rung]
        if row["target_status"] != "pass":
            _bar(ax, i, RTX3090_GIB, theme.track, zorder=2)
            ax.text(RTX3090_GIB / 2, i, "out of memory", ha="center", va="center", fontsize=8.5, color=theme.ink2,
                    zorder=4)
            ax.text(1.035, i, "–", transform=side, ha="left", va="center", fontsize=9, color=theme.ink2)
            continue
        gib, last = float(row["target_peak_reserved_gib"]), i == n - 1
        _bar(ax, i, gib, theme.accent)
        label, weight = (f"{gib:.2f} GiB", "bold") if last else (f"{gib:.2f}", "normal")
        if gib > 0.3 * xmax:  # long bar: the value fits inside
            ax.text(gib - 0.45, i, label, ha="right", va="center", fontsize=9, color="#ffffff", fontweight=weight,
                    zorder=4)
        else:
            ax.text(gib + 0.35, i, label, ha="left", va="center", fontsize=9, color=theme.ink, fontweight=weight,
                    zorder=4, bbox=_mask(theme))
        ax.text(1.035, i, f"{float(row['target_samples_per_s']):.2f}", transform=side, ha="left", va="center",
                fontsize=9, color=theme.ink2)
    _title(fig, theme, "Batch 8 on a 24 GB RTX 3090: from out of memory to 3.4 GiB",
           "The repaired model on ~570-token computed questions, microbatch 8, 20 steps, one RTX 3090, seed 0.\n"
           "Each row adds one optimization to the row above (the cumulative ladder).")
    _save(fig, out)


HARM_SEEDS = (  # added_to_r0 in seeds.csv, label
    ("sdpa", "SDPA attention"),
    ("answer_only", "Answer-only logits"),
    ("grad_checkpoint", "Gradient checkpointing"),
    ("bf16_lora", "bf16 LoRA compute"),
    ("encoder_checkpoint", "Encoder checkpointing"),
    ("tiling", "Tiled MLP"),
)
HARM_ONE_SEED = (  # pair in questions.csv, label
    ("r6 against r0 (RTX 3090)", "All six together (r6)"),
    ("r0 + channel mask against r0 (Hygon)", "Channel mask"),
)
MARGIN = 3.0  # points of Own accuracy: the loss margin of configs/eval/computed_rules.yaml


def _signed_half_up(value: float, places: int = 1) -> str:
    """A signed value rounded half up, as in the report's tables (-1.65 -> -1.7)."""
    return ("+" if value >= 0 else "\u2212") + _half_up(abs(value), places)


def fig_harm_intervals(intervals: Path, theme: Theme, out: Path) -> None:
    """Change in one-epoch accuracy against r0, with 95% intervals, against the 3-point margin."""
    seeds = pd.read_csv(intervals / "seeds.csv").set_index("added_to_r0")
    questions = pd.read_csv(intervals / "questions.csv")
    questions = questions[questions["questions"] == "all"].set_index("pair")
    rows = []  # label, change, low, high, note
    for key, label in HARM_SEEDS:
        r = seeds.loc[key]
        note = f"{int(r['seeds'])} seeds"
        if r["low"] == r["high"] == r["change"] == 0:
            note = "same answers, " + note
        rows.append((label, float(r["change"]), float(r["low"]), float(r["high"]), note))
    rows.append(None)  # gap between the two groups
    for key, label in HARM_ONE_SEED:
        r = questions.loc[key]  # loss: positive means worse, so the change is its negative
        rows.append((label, -float(r["loss"]), -float(r["high"]), -float(r["low"]), "1 seed"))
    n, row_h, top, bottom = len(rows), 0.34, 1.25, 0.85
    fig = _figure(top + bottom + row_h * n, theme)
    fw, fh = fig.get_size_inches()
    ax = _axes(fig, theme, left=2.25, bottom=bottom, width=3.95, top=top)
    ax.set_xlim(-10, 6)
    ax.set_ylim(n - 0.5, -0.5)
    ax.spines["left"].set_visible(False)
    ax.set_xticks([-9, -6, -3, 0, 3, 6], ["−9", "−6", "−3", "0", "+3", "+6"])
    ax.grid(axis="x", color=theme.grid, lw=PX)
    ax.set_axisbelow(True)
    ax.axvline(0, color=theme.ink2, lw=PX, zorder=1.5)
    ax.axvline(-MARGIN, color=theme.ink2, lw=PX, ls=(0, (4, 3)), zorder=1.5)
    over = blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(-MARGIN, 1.01, "margin", transform=over, ha="center", va="bottom", fontsize=8.2, color=theme.ink2)
    ax.set_yticks([i for i, r in enumerate(rows) if r], [r[0] for r in rows if r])
    ax.tick_params(axis="y", labelsize=9.3, labelcolor=theme.ink, pad=10)
    ax.set_xlabel("change in accuracy (points)", color=theme.ink2, fontsize=8.5, labelpad=6)
    side = blended_transform_factory(ax.transAxes, ax.transData)
    for i, row in enumerate(rows):
        if row is None:
            continue
        _, change, lo, hi, note = row
        passed = lo >= -MARGIN
        color = theme.accent if passed else theme.neutral
        if lo != hi:
            ax.plot([lo, hi], [i, i], color=color, lw=2 * PX, solid_capstyle="round", zorder=3)
        ax.plot([change], [i], ls="none", marker="o", ms=10 * PX, mfc=color if passed else theme.surface, mec=color,
                mew=2 * PX, zorder=4)
        if lo != hi:
            text = f"{_signed_half_up(change)}  [{_signed_half_up(lo)}, {_signed_half_up(hi)}]   {note}"
        else:
            text = f"0   {note}"
        ax.text(1.04, i, text, transform=side, ha="left", va="center", fontsize=8.3,
                color=theme.ink if passed else theme.ink2)
    for y_row, heading in ((0, "Added alone to r0 · Hygon · paired over seeds"),
                           (len(HARM_SEEDS) + 1, "Seed 0 · paired over 2,084 questions")):
        y = ax.transData.transform((0, y_row - 0.62))[1] / fig.dpi
        fig.text(0.25 / fw, y / fh, heading, ha="left", va="bottom", fontsize=8.6, fontweight="bold", color=theme.ink2)
    _title(fig, theme, "Do the optimizations cost accuracy? One epoch, against r0",
           "Change in Own accuracy on the 2,084-question validation bank, with 95% intervals. Filled: the whole "
           "interval lies above\n−3 points, the margin fixed before the runs. Hollow: the interval crosses it, so "
           "the comparison cannot tell.")
    fig.text(0.25 / fw, 0.12 / fh,
             "Intervals over seeds (paired t) were chosen after the results were known; over questions, paired "
             "bootstrap (10,000 samples).\nNumbers: results/2026-12-17_accuracy_intervals.",
             ha="left", va="bottom", fontsize=8, color=theme.ink2, linespacing=1.4)
    _save(fig, out)


R6_LINES = (("Own", "accent"), ("Swap", "neutral"), ("Far", "accent2"))  # column, theme color
R6_MASKS = (  # key in A2 of the attention record, label
    ("unmasked", "nothing hidden"),
    ("target_masked", "asked channel's series hidden"),
    ("series_masked", "all series tokens hidden"),
)


def fig_r6_final(final: Path, theme: Theme, out: Path) -> None:
    """The converged r6 model: validation accuracy by epoch, and accuracy with parts of the input hidden."""
    epochs = pd.read_csv(final / "release-evidence" / "validation-by-epoch.csv")
    a2 = json.loads((final / "attention" / "epoch-14-attention.json").read_text())["A2"]
    chosen = int(epochs.loc[epochs["validation_loss"].idxmin(), "epoch"])
    fig = _figure(4.4, theme)
    fw, fh = fig.get_size_inches()
    top, bottom = 1.55, 0.95

    # left: accuracy after each epoch
    ax = _axes(fig, theme, left=0.62, bottom=bottom, width=3.3, top=top)
    last = int(epochs["epoch"].max())
    ax.set_xlim(0.5, last + 0.5)
    ax.set_ylim(0, 100)
    ax.set_xticks([1, 5, 10, last])
    ax.set_yticks([0, 25, 50, 75, 100], ["0", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=theme.grid, lw=PX)
    ax.set_axisbelow(True)
    ax.set_xlabel("epoch", color=theme.ink2, fontsize=8.5, labelpad=5)
    ax.axvline(chosen, color=theme.ink2, lw=PX, ls=(0, (1.5, 2.5)), zorder=1.5)
    ax.text(chosen - 0.25, 6, f"epoch {chosen}:\nlowest\nvalidation loss", ha="right", va="bottom", fontsize=7.8,
            color=theme.ink2, linespacing=1.25, bbox=_mask(theme))
    for column, color_name in R6_LINES:
        color = getattr(theme, color_name)
        y = 100 * epochs[column].to_numpy()
        ax.plot(epochs["epoch"], y, color=color, lw=2 * PX, solid_capstyle="round", zorder=3, marker="o",
                ms=6 * PX, mfc=color, mec=theme.surface, mew=1 * PX)
    first = 100 * float(epochs.loc[epochs["epoch"] == 1, "Own"].iloc[0])
    ax.annotate(f"one epoch:\n{first:.1f}%", (1, first), xytext=(7, -2), textcoords="offset points",
                ha="left", va="top", fontsize=7.8, color=theme.ink2, linespacing=1.25)
    handles = [Line2D([], [], color=getattr(theme, color_name), lw=2 * PX, marker="o", ms=6 * PX,
                      mfc=getattr(theme, color_name), mec=getattr(theme, color_name), label=column)
               for column, color_name in R6_LINES]
    ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(0.8, 0.27), frameon=False, fontsize=8.3,
              labelcolor=theme.ink, handlelength=1.6, borderaxespad=0.2)
    fig.text(0.62 / fw, 1 - 1.28 / fh, "Accuracy after each epoch", ha="left", va="bottom", fontsize=9.5,
             fontweight="bold", color=theme.ink)
    fig.text(0.62 / fw, 1 - 1.3 / fh, "2,084 validation questions, held-out engines", ha="left", va="top",
             fontsize=8.3, color=theme.ink2)

    # right: accuracy with parts of the input hidden from the language model
    left = 5.0
    ax = _axes(fig, theme, left=left + 1.95, bottom=bottom, width=1.6, top=top)
    n = len(R6_MASKS)
    ax.set_xlim(0, 100)
    ax.set_ylim(n - 0.5, -0.5)
    ax.spines["bottom"].set_visible(False)
    ax.set_xticks([0, 50, 100], ["0", "50%", "100%"])
    ax.grid(axis="x", color=theme.grid, lw=PX)
    ax.set_axisbelow(True)
    ax.set_yticks(range(n), [label for _, label in R6_MASKS])
    ax.tick_params(axis="y", labelsize=8.6, labelcolor=theme.ink, pad=8)
    chance = 100 * float(a2["chance"])
    ax.axvline(chance, color=theme.ink2, lw=PX, ls=(0, (4, 3)), zorder=2.5)
    over = blended_transform_factory(ax.transData, ax.transAxes)
    ax.text(chance, 1.02, f"chance {chance:.1f}%", transform=over, ha="center", va="bottom", fontsize=7.8,
            color=theme.ink2)
    for i, (key, _) in enumerate(R6_MASKS):
        value = 100 * float(a2[key])
        _bar(ax, i, value, theme.accent if i == 0 else theme.accent2, thick_px=14)
        if value > 70:  # long bar: the value fits inside
            ax.text(value - 3, i, f"{value:.1f}%", ha="right", va="center", fontsize=8.5, color="#ffffff",
                    zorder=4)
        else:
            ax.text(value + 2.5, i, f"{value:.1f}%", ha="left", va="center", fontsize=8.5, color=theme.ink,
                    zorder=4, bbox=_mask(theme))
    fig.text(left / fw, 1 - 1.28 / fh, "Hiding the series from the language model", ha="left", va="bottom",
             fontsize=9.5, fontweight="bold", color=theme.ink)
    fig.text(left / fw, 1 - 1.3 / fh, f"epoch {chosen}, 256 validation questions", ha="left", va="top",
             fontsize=8.3, color=theme.ink2)

    _title(fig, theme, "The final model: all six optimizations, 15 epochs on one A10G",
           "r6 with the level bypass, batch 8, seed 0, 15 epochs on 21,515 training questions. Own: accuracy; "
           "Far and Swap: share of answers\nthat follow a far shift of the asked channel or a swapped series, "
           "where the correct answer changes.")
    text_control = 100 * float(a2["text_control"])
    count_control = 100 * float(a2["equal_count_text_control"])
    test = pd.read_csv(final / "release-evidence" / "formal-summary.csv")
    test = test[(test["variant"] == "sdpa") & (test["batch"] == 1)].iloc[0]
    fig.text(0.25 / fw, 0.12 / fh,
             f"Text controls: hiding as many text tokens as the asked channel has series tokens gives {count_control:.1f}%, "
             f"half of the other text tokens {text_control:.1f}%.\nOn the official test (3,362 questions) epoch {chosen} "
             f"scores {100 * test['Own']:.2f}% Own, {100 * test['Far']:.2f}% Far and {100 * test['Swap']:.2f}% Swap. "
             "Numbers: results/2026-12-17_modal_r6_acceptance/final-epoch-14.",
             ha="left", va="bottom", fontsize=8, color=theme.ink2, linespacing=1.4)
    _save(fig, out)


# --------------------------------------------------------------------------- accuracy

STAGES = ((1, "Understanding", "ROUGE-L"), (2, "Perception", "accuracy"),
          (3, "Reasoning", "accuracy"), (4, "Decision", "ROUGE-L"))
COMPARISONS = (
    ("Reading the signal", "SoftPrompt minus the question-only model", "sp_lora_p60", "question_only"),
    ("Wavelet denoising", "wavelet minus plain patches, same steps", "sp_lora_p60_wavelet", "sp_lora_p60"),
)


def paired_effects(train: Path) -> dict[tuple[int, int], tuple[float, float, float]]:
    """Mean paired difference in points (ROUGE-L x 100 or accuracy in %) and its 95% bootstrap
    interval, for each comparison and stage."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    runs = {run for c in COMPARISONS for run in c[2:]}
    preds = {run: [json.loads(line) for line in (train / run / "predictions.jsonl").read_text().splitlines()]
             for run in runs}

    def scores(rows: list[dict]) -> np.ndarray:
        if rows[0]["attribute"] == "close":
            return np.array([parse_options(r["prediction"]) == parse_options(r["reference"]) for r in rows], float)
        return np.array([scorer.score(r["reference"], r["prediction"])["rougeL"].fmeasure for r in rows])

    effects = {}
    for ci, (_, _, a, b) in enumerate(COMPARISONS):
        for stage, _, _ in STAGES:
            ra = [p for p in preds[a] if p["stage"] == stage]
            rb = [p for p in preds[b] if p["stage"] == stage]
            if [(p["row"], p["reference"]) for p in ra] != [(p["row"], p["reference"]) for p in rb]:
                raise ValueError(f"{a} and {b} were not evaluated on the same stage-{stage} questions")
            diff = 100 * (scores(ra) - scores(rb))
            rng = np.random.default_rng(1000 * ci + stage)
            boot = diff[rng.integers(0, len(diff), size=(10_000, len(diff)))].mean(axis=1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            effects[ci, stage] = (float(diff.mean()), float(lo), float(hi))
    return effects


def fig_accuracy_effects(effects: dict, theme: Theme, out: Path) -> None:
    fig = _figure(3.75, theme)
    fw, fh = fig.get_size_inches()
    left0, panel, column, gap = 1.95, 2.0, 1.2, 0.3
    side = None
    for ci, (title, sub, _, _) in enumerate(COMPARISONS):
        left = left0 + ci * (panel + column + gap)
        ax = _axes(fig, theme, left=left, bottom=0.95, width=panel, top=1.32)
        ax.set_xlim(-10, 10)
        ax.set_ylim(len(STAGES) - 0.5, -0.6)
        ax.spines["left"].set_visible(False)
        ax.set_xticks([-10, -5, 0, 5, 10], ["−10", "−5", "0", "+5", "+10"])
        ax.grid(axis="x", color=theme.grid, lw=PX)
        ax.set_axisbelow(True)
        ax.axvline(0, color=theme.ink2, lw=PX, zorder=1.5)
        ax.set_yticks(range(len(STAGES)))
        if ci == 0:
            ax.set_yticklabels([f"{name}, {metric}" for _, name, metric in STAGES])
            ax.tick_params(axis="y", labelsize=9.5, labelcolor=theme.ink, pad=10)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("difference (points)", color=theme.ink2, fontsize=8.5, labelpad=6)
        fig.text(left / fw, 1 - 0.98 / fh, title, ha="left", va="bottom", fontsize=9.5,
                 fontweight="bold", color=theme.ink)
        fig.text(left / fw, 1 - 1.0 / fh, sub, ha="left", va="top", fontsize=8.5, color=theme.ink2)
        side = blended_transform_factory(ax.transAxes, ax.transData)
        for i, (stage, _, _) in enumerate(STAGES):
            mean, lo, hi = effects[ci, stage]
            clear = lo > 0 or hi < 0
            color = theme.accent if clear else theme.neutral
            ax.plot([lo, hi], [i, i], color=color, lw=2 * PX, solid_capstyle="round", zorder=3)
            ax.plot([mean], [i], ls="none", marker="o", ms=10 * PX, mfc=color if clear else theme.surface,
                    mec=color if clear else theme.neutral, mew=2 * PX, zorder=4)
            ax.text(1.06, i, f"{_signed(mean)}  [{_signed(lo)}, {_signed(hi)}]", transform=side, ha="left",
                    va="center", fontsize=8.5, color=theme.ink if clear else theme.ink2)
    _title(fig, theme, "Accuracy preview on the clean test split (one seed, not final)",
           "Paired differences over the same 300 test questions per stage, with 95% bootstrap intervals. "
           "Filled: the interval excludes zero.")
    fig.text(0.25 / fw, 0.14 / fh,
             "The question-only model trained for one epoch and the SoftPrompt models for 0.46 epoch, "
             "so only the right panel compares like with like.", ha="left", va="bottom", fontsize=8.2,
             color=theme.ink2)
    _save(fig, out)


# --------------------------------------------------------------------------- signal use

ARMS = (  # run folder, label, uses the statistics text, encoder-only warm-up
    ("x0_text_window", "default prompt", True, False),
    ("x1_notext_raw", "no statistics text", False, False),
    ("x2_text_window_warm", "default + warm-up", True, True),
    ("x3_notext_raw_warm", "no text + warm-up", False, True),
)
EPOCH_RUNS = (
    ("y0_text_window_1ep", "default prompt", True),
    ("y1_notext_raw_1ep", "no statistics text", False),
)


def _token_change(train: Path, run: str) -> tuple[np.ndarray, np.ndarray]:
    log = pd.read_csv(train / run / "train_log.csv")
    return log["step"].to_numpy(), log["token_change"].to_numpy()


def fig_token_change(results: Path, theme: Theme, out: Path) -> None:
    """How much the time-series tokens change with the input, over training."""
    fig = _figure(4.1, theme)
    fw, fh = fig.get_size_inches()
    panels = (
        ("5,000 steps, four recipes", [(r, lab, text, warm) for r, lab, text, warm in ARMS], 5000,
         {"x0_text_window": -0.03, "x3_notext_raw_warm": 0.05}),
        ("One epoch (10,768 steps)", [(r, lab, text, False) for r, lab, text in EPOCH_RUNS], 10768, {}),
    )
    for pi, (title, runs, last, nudge) in enumerate(panels):
        left = 0.62 + pi * 4.33
        ax = _axes(fig, theme, left=left, bottom=0.62, width=2.25, top=1.3)
        ax.set_xlim(0, last)
        ax.set_ylim(0, 0.9)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xticks([0, last // 2, last], ["0", f"{last // 2:,}", f"{last:,}"])
        ax.grid(axis="y", color=theme.grid, lw=PX)
        ax.set_axisbelow(True)
        ax.axhline(0.10, color=theme.ink2, lw=PX, ls=(0, (1.5, 2.5)), zorder=1.5)
        ax.set_xlabel("optimizer step", color=theme.ink2, fontsize=8.5, labelpad=5)
        if pi == 0:
            ax.set_ylabel("token change when the series is replaced", color=theme.ink2, fontsize=8.5, labelpad=8)
        fig.text(left / fw, 1 - 1.02 / fh, title, ha="left", va="bottom", fontsize=9.5,
                 fontweight="bold", color=theme.ink)
        for run, label, text, warm in runs:
            steps, value = _token_change(results / "train", run)
            color = theme.neutral if text else theme.accent
            ax.plot(steps, value, color=color, lw=2 * PX, ls=(0, (5, 2.5)) if warm else "-",
                    solid_capstyle="round", zorder=3)
            ax.text(last * 1.03, value[-1] + nudge.get(run, 0.0), f"{label}  {value[-1]:.2f}", ha="left",
                    va="center", fontsize=8.5, color=theme.ink if not text else theme.ink2, clip_on=False)
    _title(fig, theme, "How much the time-series tokens depend on the input, during training",
           "Mean relative change of a time-series token when its series is replaced by another sample's "
           "(32 fixed training samples).\nA fresh encoder gives about 0.5; below the dotted line (0.10) it counts "
           "as collapsed. Dashed: encoder and projector trained alone for 1,500 steps first.")
    _save(fig, out)


def fig_series_swap(starter: Path, results: Path, theme: Theme, out: Path) -> None:
    """Score lost when only the series is replaced by another record's, per model."""
    rows = (
        ("Default prompt, all stages, 1 epoch", starter / "analysis" / "signal_report_starter_p60.json", "signal_other_series"),
        ("Default prompt, stages 1-2, 1 epoch", results / "analysis" / "signal_report_y0_text_window_1ep.json", "swap_series"),
        ("No statistics text, stages 1-2, 1 epoch", results / "analysis" / "signal_report_y1_notext_raw_1ep.json", "swap_series"),
    )
    reports = [(label, json.loads(path.read_text()), control) for label, path, control in rows]
    fig = _figure(3.2, theme)
    fw, fh = fig.get_size_inches()
    panels = (("1", "Stage 1, ROUGE-L"), ("2", "Stage 2, accuracy"))
    left0, panel, column, gap = 2.75, 1.55, 1.25, 0.25
    for pi, (stage, title) in enumerate(panels):
        left = left0 + pi * (panel + column + gap)
        ax = _axes(fig, theme, left=left, bottom=0.62, width=panel, top=1.3)
        ax.set_xlim(-4, 16)
        ax.set_ylim(len(reports) - 0.5, -0.6)
        ax.spines["left"].set_visible(False)
        ax.set_xticks([0, 5, 10, 15], ["0", "+5", "+10", "+15"])
        ax.grid(axis="x", color=theme.grid, lw=PX)
        ax.set_axisbelow(True)
        ax.axvline(0, color=theme.ink2, lw=PX, zorder=1.5)
        ax.set_yticks(range(len(reports)))
        if pi == 0:
            ax.set_yticklabels([label for label, _, _ in reports])
            ax.tick_params(axis="y", labelsize=9.2, labelcolor=theme.ink, pad=10)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("points lost", color=theme.ink2, fontsize=8.5, labelpad=5)
        fig.text(left / fw, 1 - 1.02 / fh, title, ha="left", va="bottom", fontsize=9.5, fontweight="bold",
                 color=theme.ink)
        side = blended_transform_factory(ax.transAxes, ax.transData)
        for i, (_, report, control) in enumerate(reports):
            mean, lo, hi = (100 * v for v in report["stages"][stage]["controls"][control]["normal_minus_control"])
            clear = lo > 0 or hi < 0
            color = theme.accent if clear else theme.neutral
            ax.plot([lo, hi], [i, i], color=color, lw=2 * PX, solid_capstyle="round", zorder=3)
            ax.plot([mean], [i], ls="none", marker="o", ms=10 * PX, mfc=color if clear else theme.surface,
                    mec=color, mew=2 * PX, zorder=4)
            ax.text(1.06, i, f"{_signed(mean)}  [{_signed(lo)}, {_signed(hi)}]", transform=side, ha="left",
                    va="center", fontsize=8.5, color=theme.ink if clear else theme.ink2)
    _title(fig, theme, "Does the answer change when only the series is replaced?",
           "Score with the question's own series minus the score with another record's series (same statistics "
           "text where there is one).\n95% intervals resample windows. Filled: the interval excludes zero.")
    _save(fig, out)


# --------------------------------------------------------------------------- where the series is lost

FLOW_RUNS = (  # flow file, label, has the statistics text, line style
    ("untrained_notext", "untrained", False, (0, (1.5, 2.5))),
    ("starter_p60", "statistics text (default prompt)", True, "-"),
    ("P2_pos002_full", "statistics text, position std 0.02", True, (0, (5, 2.5))),
    ("A_notext", "no statistics text", False, "-"),
    ("N_notext_norm", "no text, token norm 0.92", False, (0, (5, 2.5))),
)


def fig_attention_flow(results: Path, theme: Theme, out: Path) -> None:
    """Attention of the answer position to the time-series tokens, and what a linear probe
    reads there, per layer, for the perception stage."""
    flows = {run: json.loads((results / "flow" / f"{run}.json").read_text()) for run, *_ in FLOW_RUNS}
    series = flows["starter_p60"]["kinds"].index("series")
    fig = _figure(4.5, theme)
    fw, fh = fig.get_size_inches()
    handles = []
    for pi in range(2):
        left = 0.62 + pi * 4.33
        ax = _axes(fig, theme, left=left, bottom=0.62, width=3.5, top=1.72)
        ax.grid(axis="y", color=theme.grid, lw=PX)
        ax.set_axisbelow(True)
        for run, label, text, style in FLOW_RUNS:
            d = flows[run]
            if pi == 0:
                y = [100 * row[series] for row in d["attention"]["2"]["answer_to_by_layer"]]
                x = range(1, len(y) + 1)
            else:
                y = [100 * v for v in d["probes"]["stage2_answer_at_answer_position"]["accuracy_by_layer"]]
                x = range(len(y))
            color = theme.ink2 if run.startswith("untrained") else (theme.neutral if text else theme.accent)
            ax.plot(x, y, color=color, lw=2 * PX, ls=style, solid_capstyle="round", zorder=3)
            if pi == 0:
                handles.append(Line2D([], [], color=color, lw=2 * PX, ls=style, label=label))
        if pi == 0:
            ax.set_yscale("log")
            ax.set_ylim(0.08, 70)
            ax.set_yticks([0.1, 1, 10, 50], ["0.1%", "1%", "10%", "50%"])
            ax.set_xticks([1, 4, 8, 12, 16])
            ax.set_xlabel("decoder layer", color=theme.ink2, fontsize=8.5, labelpad=5)
            title = "Attention from the answer position to the series tokens"
        else:
            majority = 100 * flows["starter_p60"]["probes"]["stage2_answer_at_answer_position"]["most_frequent_answer_per_type"]
            ax.axhline(majority, color=theme.ink2, lw=PX, ls=(0, (1.5, 2.5)), zorder=1.5)
            ax.text(0.2, majority + 0.5, "most frequent answer", fontsize=8, color=theme.ink2, va="bottom", bbox=_mask(theme))
            ax.set_ylim(55, 80)
            ax.set_yticks([55, 60, 65, 70, 75, 80], ["55%", "60%", "65%", "70%", "75%", "80%"])
            ax.set_xticks([0, 4, 8, 12, 16])
            ax.set_xlabel("hidden state after layer (0: input)", color=theme.ink2, fontsize=8.5, labelpad=5)
            title = "Answer read off the answer position by a linear probe"
        fig.text(left / fw, 1 - 1.5 / fh, title, ha="left", va="bottom", fontsize=9.5, fontweight="bold", color=theme.ink)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.2 / fw, 1 - 0.86 / fh), ncol=3, frameon=False,
               fontsize=8.5, labelcolor=theme.ink, handlelength=2.6, columnspacing=1.6)
    _title(fig, theme, "Trained models stop attending to the time-series tokens",
           "Perception questions (stage 2). Training lowers the attention the answer position gives to the "
           "time-series tokens from up to 45% to a few percent,\nwith or without the statistics text. The answer "
           "becomes readable at the answer position only when the text is there.")
    _save(fig, out)


def fig_position_ablation(baseline: Path, results: Path, theme: Theme, out: Path) -> None:
    """Token change over training with the position embedding started at std 1.0 and at 0.02."""
    fig = _figure(4.1, theme)
    fw, fh = fig.get_size_inches()
    panels = (
        ("Stages 1-2, 5,000 steps", 5000,
         ((baseline / "train", "x0_text_window", "std 1.0", theme.neutral),
          (results / "train", "P1_pos002_5000steps", "std 0.02", theme.accent))),
        ("All four stages, 14,402 steps", 14402,
         ((results / "train", "P2_pos002_full", "std 0.02", theme.accent),)),
    )
    for pi, (title, last, runs) in enumerate(panels):
        left = 0.62 + pi * 4.33
        ax = _axes(fig, theme, left=left, bottom=0.62, width=2.25, top=1.45)
        ax.set_xlim(0, last)
        ax.set_ylim(0, 0.9)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
        ax.set_xticks([0, last // 2, last], ["0", f"{last // 2:,}", f"{last:,}"])
        ax.grid(axis="y", color=theme.grid, lw=PX)
        ax.set_axisbelow(True)
        ax.axhline(0.10, color=theme.ink2, lw=PX, ls=(0, (1.5, 2.5)), zorder=1.5)
        ax.set_xlabel("optimizer step", color=theme.ink2, fontsize=8.5, labelpad=5)
        if pi == 0:
            ax.set_ylabel("token change when the series is replaced", color=theme.ink2, fontsize=8.5, labelpad=8)
        fig.text(left / fw, 1 - 1.17 / fh, title, ha="left", va="bottom", fontsize=9.5, fontweight="bold", color=theme.ink)
        for folder, run, label, color in runs:
            steps, value = _token_change(folder, run)
            ax.plot(steps, value, color=color, lw=2 * PX, solid_capstyle="round", zorder=3)
            ax.text(last * 1.03, value[-1], f"{label}  {value[-1]:.2f}", ha="left", va="center", fontsize=8.5,
                    color=theme.ink if color == theme.accent else theme.ink2, clip_on=False)
        if pi == 1:
            ax.plot([last], [0.0003], marker="o", ms=4, color=theme.neutral, clip_on=False, zorder=4)
            ax.text(last * 1.03, 0.03, "std 1.0  0.0003", ha="left", va="center", fontsize=8.5,
                    color=theme.ink2, clip_on=False)
    _title(fig, theme, "The position embedding's starting size decides whether the encoder collapses",
           "Default prompt (statistics text, per-window z-scoring). The encoder adds a position embedding of "
           "std 1.0 to patch content of about 0.57;\nstarted at 0.02 instead, its output keeps depending on the "
           "input. Below the dotted line (0.10) it counts as collapsed.")
    _save(fig, out)


# --------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results/2026-11-08_h200")
    ap.add_argument("--starter-results", default="results/2026-11-10_h200")
    ap.add_argument("--signal-results", default="results/2026-11-11_h200")
    ap.add_argument("--flow-results", default="results/2026-11-18_h200")
    ap.add_argument("--sparse-results", default="results/2026-12-09_h200_sparse")
    ap.add_argument("--a100-sparse-results", default="results/2026-12-07_a100/performance")
    ap.add_argument("--long-results", default="results/2026-12-09_long_runs")
    ap.add_argument("--ladder-results", default="results/2026-12-15_cookbook_ladder")
    ap.add_argument("--intervals-results", default="results/2026-12-17_accuracy_intervals")
    ap.add_argument("--final-results", default="results/2026-12-17_modal_r6_acceptance/final-epoch-14")
    ap.add_argument("--only", default="", help="comma-separated figure names (default: all)")
    args = ap.parse_args()
    results = ROOT / args.results
    only = {name for name in args.only.split(",") if name}
    want = lambda name: not only or name in only  # noqa: E731
    _style()

    mem, gpu_gib = load_memory(results)
    if want("accuracy_effects"):
        effects = paired_effects(results / "train")
        for ci, (title, _, _, _) in enumerate(COMPARISONS):
            for stage, name, _ in STAGES:
                mean, lo, hi = effects[ci, stage]
                print(f"{title:20s} {name:13s} {mean:+5.1f} [{lo:+5.1f}, {hi:+5.1f}]")
    sparse, long_runs = ROOT / args.sparse_results, ROOT / args.long_results
    ladder, intervals, final = ROOT / args.ladder_results, ROOT / args.intervals_results, ROOT / args.final_results

    for theme in (LIGHT, DARK):
        if want("memory_10cycle"):
            fig_memory_10cycle(mem, gpu_gib, theme, results / "figures" / f"memory_10cycle_{theme.name}.png")
        if want("memory_window"):
            fig_memory_window(mem, gpu_gib, theme, results / "figures" / f"memory_window_{theme.name}.png")
        if want("memory_vs_tokens"):
            fig_memory_vs_tokens(mem, gpu_gib, theme, results / "figures" / f"memory_vs_tokens_{theme.name}.png")
        if want("accuracy_effects"):
            fig_accuracy_effects(effects, theme, results / "figures" / f"accuracy_effects_{theme.name}.png")
        signal, starter = ROOT / args.signal_results, ROOT / args.starter_results
        if (signal / "train").is_dir():
            if want("token_change"):
                fig_token_change(signal, theme, signal / "figures" / f"token_change_{theme.name}.png")
            if want("series_swap"):
                fig_series_swap(starter, signal, theme, signal / "figures" / f"series_swap_{theme.name}.png")
        flow = ROOT / args.flow_results
        if (flow / "flow").is_dir():
            if want("attention_flow"):
                fig_attention_flow(flow, theme, flow / "figures" / f"attention_flow_{theme.name}.png")
            if want("position_ablation"):
                fig_position_ablation(signal, flow, theme,
                                      flow / "figures" / f"position_ablation_{theme.name}.png")
        if want("sparse_speedup") and (sparse / "kernel").is_dir():
            fig_sparse_speedup(sparse, ROOT / args.a100_sparse_results, theme,
                               sparse / "figures" / f"sparse_speedup_{theme.name}.png")
        if want("fix1_bypass") and long_runs.is_dir():
            fig_fix1_bypass(long_runs, theme, long_runs / "figures" / f"fix1_bypass_{theme.name}.png")
        if want("ladder_3090") and (ladder / "ladder.csv").is_file():
            fig_ladder_3090(ladder, theme, ladder / "figures" / f"ladder_3090_{theme.name}.png")
        if want("harm_intervals") and (intervals / "seeds.csv").is_file():
            fig_harm_intervals(intervals, theme, intervals / "figures" / f"harm_intervals_{theme.name}.png")
        if want("r6_final") and (final / "release-evidence").is_dir():
            fig_r6_final(final, theme, final / "figures" / f"r6_final_{theme.name}.png")


if __name__ == "__main__":
    main()
