#!/usr/bin/env python
"""Draw the README diagrams, each in a light and a dark version, into assets/diagrams.

    PYTHONPATH=src python scripts/readme_diagrams.py
    PYTHONPATH=src python scripts/readme_diagrams.py --only architecture,sparse_mask

    architecture   the model and where each change acts
    tokens         what the language model reads: one input as a token sequence
    memory         what each training-memory change removes, with the measured peaks
    sparse_mask    the channel block-sparse mask, computed by models/sparse.py on a small layout
    ibm            why the series was not read, and the level bypass and condition residual
    data           the dataset and evaluation fixes, and the three computed question types

The numbers on the diagrams are measured results in results/; docs/README.md names their sources.
Colours and fonts are those of scripts/readme_figures.py: gray for the released model, blue for the
HPML changes and orange for the IBM-track changes.
"""

from __future__ import annotations

import argparse
import textwrap
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from readme_figures import DARK, LIGHT, PX, ROOT, WIDTH, Theme, _save, _style  # noqa: E402

MONO = ["Menlo", "DejaVu Sans Mono"]


@dataclass(frozen=True)
class Warm:
    """The IBM-track accent: a tag fill, an edge and a text colour (text on the fill is above 4.5:1)."""

    fill: str
    edge: str
    ink: str


WARM = {"light": Warm("#fdf1ea", "#f47230", "#ad4a14"), "dark": Warm("#2f1a0f", "#e76624", "#f4a77a")}


class Board:
    """A figure drawn in inches: x from 0 to WIDTH, y from 0 at the bottom to the height."""

    def __init__(self, theme: Theme, height: float, title: str, subtitle: str = ""):
        _style()
        self.t = theme
        self.w = WARM[theme.name]
        self.fig = plt.figure(figsize=(WIDTH, height), dpi=100)
        self.fig.patch.set_facecolor(theme.surface)
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, WIDTH)
        self.ax.set_ylim(0, height)
        self.ax.axis("off")
        self.renderer = self.fig.canvas.get_renderer()
        self.text(0.25, height - 0.2, title, size=11.5, weight="bold", va="top")
        if subtitle:
            self.text(0.25, height - 0.46, subtitle, size=9, color=theme.ink2, va="top", linespacing=1.45)

    # ------------------------------------------------------------------ primitives
    def width_of(self, artist) -> float:
        return artist.get_window_extent(self.renderer).width / self.fig.dpi

    def text(self, x, y, s, size=9.0, color=None, weight="normal", ha="left", va="center", fit=None, z=6, **kw):
        t = self.ax.text(x, y, s, fontsize=size, color=color or self.t.ink, fontweight=weight, ha=ha, va=va,
                         zorder=z, **kw)
        if fit is not None:
            while self.width_of(t) > fit and t.get_fontsize() > 6.6:
                t.set_fontsize(t.get_fontsize() - 0.2)
        return t

    def para(self, x, y_top, s, width, size=8.3, color=None, **kw):
        """Text wrapped to about `width` inches, top-aligned."""
        chars = max(12, int(width / (size * 0.0068)))
        return self.text(x, y_top, textwrap.fill(s, chars), size=size, color=color or self.t.ink2, va="top",
                         linespacing=1.4, **kw)

    def rect(self, x, y, w, h, fill, edge=None, lw=1.0, radius=0.06, dashed=False, z=2):
        self.ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}", facecolor=fill,
            edgecolor=edge or fill, lw=lw * PX, ls=(0, (4, 3)) if dashed else "-", zorder=z))

    def cell(self, x, y, w, h, fill, z=3, edge="none", lw=0.0):
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=edge, lw=lw, zorder=z))

    def colors(self, kind: str) -> tuple[str, str, str]:
        if kind == "hpml":
            return self.t.tag_fill, self.t.accent, self.t.tag_ink
        if kind == "ibm":
            return self.w.fill, self.w.edge, self.w.ink
        return self.t.surface, self.t.box_edge, self.t.ink

    def box(self, x, y, w, h, title, sub="", kind="base", size=9.6):
        fill, edge, ink = self.colors(kind)
        self.rect(x, y, w, h, fill, edge)
        cx = x + w / 2
        if sub:
            self.text(cx, y + h * 0.64, title, size=size, weight="bold", ha="center", color=ink, fit=w - 0.16)
            self.text(cx, y + h * 0.29, sub, size=8.3, ha="center", color=self.t.ink2, fit=w - 0.14)
        else:
            self.text(cx, y + h / 2, title, size=size, weight="bold", ha="center", color=ink, fit=w - 0.16)

    def tag(self, x, y, w, h, s, kind="hpml", size=8.3, dashed=False):
        fill, edge, ink = self.colors(kind)
        self.rect(x, y, w, h, fill, edge, radius=0.05, dashed=dashed)
        self.text(x + w / 2, y + h / 2, s, size=size, ha="center", color=ink, fit=w - 0.14)

    def lane(self, x, y, w, h, title, sub="", label_y=None):
        self.rect(x, y, w, h, self.t.lane, self.t.lane_edge, radius=0.1, z=1)
        yc = y + h / 2 if label_y is None else label_y
        self.text(x + 0.14, yc + (0.1 if sub else 0), title, size=9.6, weight="bold")
        if sub:
            self.text(x + 0.14, yc - 0.13, sub, size=8.3, color=self.t.ink2)

    def arrow(self, points, color=None, lw=1.2, dashed=False, head=True, z=3):
        color = color or self.t.ink2
        pts = [tuple(p) for p in points]
        if dashed:  # a dashed body and a solid head over the last 0.1 inch
            (x0, y0), (x1, y1) = pts[-2], pts[-1]
            d = float(np.hypot(x1 - x0, y1 - y0))
            cut = (x1 - (x1 - x0) * 0.1 / d, y1 - (y1 - y0) * 0.1 / d)
            xs, ys = zip(*(pts[:-1] + [cut]))
            self.ax.plot(xs, ys, color=color, lw=lw * PX, ls=(0, (3, 2.4)), zorder=z, solid_joinstyle="miter")
            pts = [cut, pts[-1]]
        codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(pts) - 1)
        self.ax.add_patch(FancyArrowPatch(path=MplPath(pts, codes), arrowstyle="-|>" if head else "-",
                                          mutation_scale=9, lw=lw * PX, color=color, zorder=z,
                                          joinstyle="miter", capstyle="butt"))

    def plus(self, x, y, r=0.075, kind="ibm"):
        _, edge, ink = self.colors(kind)
        self.ax.add_patch(Circle((x, y), r, facecolor=self.t.surface, edgecolor=edge, lw=1.1 * PX, zorder=5))
        self.text(x, y + 0.004, "+", size=9.5, weight="bold", ha="center", color=ink, z=7)

    def legend(self, x, y, items, size=8.3, gap=0.28):
        """Swatches with labels in one row; returns the x after the last label."""
        for fill, edge, label in items:
            self.rect(x, y - 0.065, 0.13, 0.13, fill, edge, radius=0.025, z=4)
            t = self.text(x + 0.2, y, label, size=size, color=self.t.ink2)
            x += 0.2 + self.width_of(t) + gap
        return x

    def save(self, path: Path) -> None:
        _save(self.fig, path)


# --------------------------------------------------------------------------- the model


def architecture(theme: Theme, out: Path) -> None:
    """The model as in the report's Fig. 1: orange marks the repairs, blue the training optimizations."""
    b = Board(theme, 5.2, "The model, and where each change acts",
              "OpenTSLM-SoftPrompt with Llama-3.2-1B. Gray boxes are the released model; orange marks the repairs "
              "that make it read\nthe series (part 1); blue marks the six training optimizations (part 2). The "
              "dashed channel mask is optional and was dropped.")
    t, w = b.t, b.w
    b.lane(0.25, 2.42, 8.3, 1.83, "Series", "per channel", label_y=3.54)
    b.lane(0.25, 0.12, 8.3, 2.18, "Text + LLM", "soft prompt", label_y=1.74)
    h = 0.68
    xs = (1.4, 2.9, 4.4, 6.0)  # left edges of the first four columns
    ws = (1.25, 1.25, 1.35, 1.2)

    # series path
    y = 3.2
    for x, wd, (title, sub) in zip(xs, ws, (("Sensor window", "33 channels × 600 steps"),
                                            ("Normalize", "z-score each channel"),
                                            ("Encoder", "p samples → 1 token"),
                                            ("Projector", "128 → 2048 dims")), strict=True):
        b.box(x, y, wd, h, title, sub)
    mid = y + h / 2
    for i in range(3):
        b.arrow([(xs[i] + ws[i], mid), (xs[i + 1], mid)])
    b.tag(xs[2], 2.84, ws[2], 0.25, "position std 0.02", kind="ibm")
    b.tag(xs[2], 2.53, ws[2], 0.25, "encoder checkpointing")

    # projector output, plus the bypass, into the soft prompt
    px, node, gap, sx = xs[3] + ws[3] / 2, 2.94, 2.36, xs[2] + ws[2] / 2
    b.arrow([(px, y), (px, node + 0.075)], head=False)
    b.plus(px, node)
    b.arrow([(px, node - 0.075), (px, gap), (sx, gap), (sx, 2.08)])
    top, dot, right = 4.06, xs[2] - 0.125, 7.75
    b.ax.add_patch(Circle((dot, mid), 0.03, color=w.edge, zorder=6))
    b.arrow([(dot, mid), (dot, top), (right, top), (right, node), (px + 0.075, node)], color=w.edge)
    b.text((dot + right) / 2, top + 0.1, "level bypass: each patch's mean and std through one linear layer",
           size=8.3, ha="center", color=w.ink, fit=3.6)

    # the statistics that the released prompt writes as text
    nx, tx = xs[1] + 0.12, xs[0] + ws[0] / 2
    b.arrow([(nx, y), (nx, gap), (tx, gap), (tx, 2.08)], dashed=True)
    b.text(nx - 0.08, 2.72, "mean and std, as text", size=8.3, ha="right", color=t.ink2)
    b.tag(nx + 0.12, 2.84, xs[1] + ws[1] - nx - 0.12, 0.25, "off when repaired", kind="ibm")

    # text path and language model
    y2 = 1.4
    out_x, out_w = 7.48, 1.0
    for x, wd, (title, sub) in zip(xs + (out_x,), ws + (out_w,), (("Prompt text", "header, lines, question"),
                                                              ("Text tokens", "Llama embedding"),
                                                              ("Soft prompt", "text and series tokens"),
                                                              ("Llama-3.2-1B", "16 layers, LoRA r16"),
                                                              ("Output layer", "answer")), strict=True):
        b.box(x, y2, wd, h, title, sub)
    mid2 = y2 + h / 2
    for x0, x1 in ((xs[0] + ws[0], xs[1]), (xs[1] + ws[1], xs[2]), (xs[2] + ws[2], xs[3]), (xs[3] + ws[3], out_x)):
        b.arrow([(x0, mid2), (x1, mid2)])
    b.tag(xs[0], 1.03, xs[1] + ws[1] - xs[0], 0.25, "repaired: no mean or std in the text", kind="ibm")
    llama_w = 1.66
    llama_x = px - llama_w / 2
    for i, s in enumerate(("SDPA, gradient checkpointing", "bf16 LoRA compute, tiled MLP")):
        b.tag(llama_x, 1.03 - i * 0.33, llama_w, 0.25, s)
    b.tag(llama_x, 1.03 - 2 * 0.33, llama_w, 0.25, "channel mask (optional)", dashed=True)
    b.tag(out_x, 1.03, out_w, 0.25, "answer-only logits")
    b.save(out)


def tokens(theme: Theme, out: Path) -> None:
    H = 5.95
    dy = H - 5.45  # section 1 keeps its distance from the title; section 2 gets the extra room
    b = Board(theme, H, "What the language model reads, and why the length matters",
              "Llama-3.2-1B reads each input as one sequence of tokens. Every sensor channel adds a short text line "
              "and its series tokens,\nwhich the encoder makes from every p samples of that channel. Top: one input, "
              "schematic. Bottom: three inputs, drawn to scale.")
    t, w = b.t, b.w

    # 1 · one input, schematic: header, 33 x (text line, series tokens), question, answer
    b.text(0.25, 4.36 + dy, "1 · One engine window, as the model reads it", size=9.8, weight="bold")
    b.text(0.25, 4.17 + dy, "33 channels × 600 samples, p = 4 samples per token. Not to scale.", size=8.3, color=t.ink2)
    y, h, gap = 3.3 + dy, 0.42, 0.04
    styles = {"text": (t.track, t.box_edge, t.ink), "series": (t.tag_fill, t.accent, t.tag_ink),
              "answer": (w.fill, w.edge, w.ink)}
    blocks = [("header", 0.66, "text", None), ("text line", 0.5, "text", 1), ("150 series tokens", 1.3, "series", 1),
              ("text line", 0.5, "text", 2), ("150 series tokens", 1.3, "series", 2), ("…", 0.45, None, None),
              ("text line", 0.5, "text", 33), ("150 series tokens", 1.3, "series", 33),
              ("question", 0.75, "text", None), ("answer", 0.6, "answer", None)]
    x, where = 0.25, {}
    for label, wd, kind, channel in blocks:
        if kind is None:
            b.text(x + wd / 2, y + h / 2, label, size=12, ha="center", color=t.ink2)
        else:
            fill, edge, ink = styles[kind]
            b.rect(x, y, wd, h, fill, edge, radius=0.04)
            b.text(x + wd / 2, y + h / 2, label, size=8.3, ha="center", color=ink, fit=wd - 0.1)
        where.setdefault(channel, []).append((x, x + wd))
        x += wd + gap
    for channel, spans in where.items():  # a bracket over each channel's text line and series tokens
        if channel is None:
            continue
        xa, xb = spans[0][0], spans[-1][1]
        yb = y + h + 0.08
        b.ax.plot([xa, xa, xb, xb], [yb - 0.04, yb, yb, yb - 0.04], color=t.ink2, lw=PX, zorder=4)
        b.text((xa + xb) / 2, yb + 0.12, f"channel {channel}", size=8.3, ha="center", color=t.ink2)
    ga, gb = where[None][1]  # the gap between channel 2 and channel 33
    b.text((ga + gb) / 2, y + h + 0.2, "channels 3–32", size=8.3, ha="center", color=t.ink2)

    # what a text line says, and where the series tokens come from
    lx = sum(where[1][0]) / 2
    b.arrow([(lx, y - 0.01), (lx, 3.02 + dy)], head=False)
    b.text(0.25, 2.9 + dy, "Channel 1, mean 0.4123, std 0.0871:", size=7.8, color=t.ink, fontfamily=MONO)
    sa, sb = where[2][1]
    rng = np.random.default_rng(3)
    xs = np.linspace(sa, sb, 150)
    wave = 2.85 + dy + 0.07 * np.sin(np.linspace(0, 5 * np.pi, 150)) + 0.025 * rng.standard_normal(150)
    for k in range(1, 20):  # patches, drawn coarser than p = 4
        px = sa + k * (sb - sa) / 20
        b.ax.plot([px, px], [2.72 + dy, 2.98 + dy], color=t.grid, lw=PX, zorder=3)
    b.ax.plot(xs, wave, color=t.ink2, lw=1.1 * PX, zorder=4)
    b.arrow([((sa + sb) / 2, 3.0 + dy), ((sa + sb) / 2, y - 0.01)], color=t.accent)
    b.text(sb + 0.12, 2.94 + dy, "600 samples of a channel. The encoder turns", size=8.3, color=t.ink2)
    b.text(sb + 0.12, 2.76 + dy, "every p = 4 samples into one token: 150 tokens.", size=8.3, color=t.ink2)
    b.text(0.25, 2.45 + dy, "33 × 150 = 4,950 series tokens, plus 716 text and answer tokens: 5,666 tokens in all.",
           size=8.6, color=t.ink)

    # 2 · three inputs to scale
    b.text(0.25, 2.53, "2 · Three inputs, drawn to the same scale", size=9.8, weight="bold")
    b.text(0.25, 2.34, "Attention compares every token with every earlier one, so its work grows with the square "
                       "of the length.", size=8.3, color=t.ink2)
    x0, per = 2.35, 4.65 / 52000  # inches per token
    lx_len, lx_att = 7.42, 8.15
    b.text((lx_len + lx_att) / 2, 2.12, "vs one window", size=8.3, ha="center", color=t.ink2)
    b.text(lx_len, 1.96, "length", size=8.3, ha="center", color=t.ink2)
    b.text(lx_att, 1.96, "attention", size=8.3, ha="center", color=t.ink2)
    rows = [("One engine window", "p = 4 · 5,666 tokens", 4950, 716, "1×", "1×"),
            ("10-cycle history", "p = 4 · about 50,200 tokens", 49500, 700, "8.9×", "79×"),
            ("Computed question", "p = 60 · about 570 tokens", 330, 240, "0.10×", "0.01×")]
    base, top = 0.55, 1.84
    for k in range(0, 50001, 10000):
        gx = x0 + k * per
        b.ax.plot([gx, gx], [base, top + 0.02], color=t.grid, lw=PX, zorder=1)
        b.text(gx, base - 0.1, f"{k // 1000}k" if k else "0", size=7.8, ha="center", color=t.ink2)
    b.text(x0 + 52000 * per, base - 0.1, "tokens", size=7.8, ha="left", color=t.ink2)
    for i, (name, sub, series, text, length, attention) in enumerate(rows):
        yc = 1.66 - i * 0.44
        b.text(0.25, yc + 0.07, name, size=9.2, weight="bold")
        b.text(0.25, yc - 0.1, sub, size=8.1, color=t.ink2)
        b.cell(x0, yc - 0.1, series * per, 0.2, t.accent, z=3)
        b.cell(x0 + series * per, yc - 0.1, max(text * per, 0.008), 0.2, t.neutral, z=3)
        b.text(lx_len, yc, length, size=9.2, ha="center", weight="bold")
        b.text(lx_att, yc, attention, size=9.2, ha="center", weight="bold")
    ox = x0 + 10617 * per
    b.ax.plot([ox, ox], [base, top + 0.04], color=t.ink, lw=1.1 * PX, ls=(0, (3, 2.4)), zorder=4)
    mask = dict(boxstyle="square,pad=0.08", facecolor=t.surface, edgecolor="none")  # keeps grid lines off the text
    b.text(ox + 0.07, 1.72, "released code: out of memory at 10,617 tokens", size=8.1, color=t.ink, bbox=mask)
    b.text(ox + 0.07, 1.56, "(141 GB H200). With the HPML changes: 10.3 GiB at 50,217.", size=8.1,
           color=t.ink2, bbox=mask)
    b.legend(0.25, 0.2, [(t.accent, None, "series tokens (from the encoder)"), (t.neutral, None, "text tokens")])
    b.text(8.55, 0.2, "attention: (50,200 ÷ 5,666)² ≈ 79", size=8.1, ha="right", color=t.ink2)
    b.save(out)


# --------------------------------------------------------------------------- HPML A


def memory(theme: Theme, out: Path) -> None:
    b = Board(theme, 4.75, "Where the training memory went, and what each change removes",
              "One training step on one engine window (5,666 tokens): Llama-3.2-1B with LoRA, batch 1, one H200. "
              "Peak reserved\nmemory after each change; each change is added to the ones before.")
    t = b.t
    cw, gap, y0, y1 = 2.62, 0.22, 0.95, 3.72
    cards = [
        ("1 · SDPA attention", "125.7 → 26.4 GiB",
         "Eager attention, as released, keeps the 5,666 × 5,666 attention probabilities of every head and "
         "layer for the backward pass. SDPA works block by block and keeps only its output."),
        ("2 · Logits for the answer only", "26.4 → 17.0 GiB",
         "The LM head turns every position into 128,256 logits, kept in fp32 for the loss. Only the answer "
         "tokens have labels, so only their positions go through the head."),
        ("3 · Gradient checkpointing", "17.0 → 4.8 GiB",
         "Each of the 16 decoder layers keeps its intermediate tensors until the backward pass. With "
         "checkpointing it keeps only its input and recomputes the rest: 243\u00a0ms per step instead of 180\u00a0ms."),
    ]
    gray, blue, line = t.neutral, t.accent, t.axis
    for i, (title, number, body) in enumerate(cards):
        cx = 0.25 + i * (cw + gap)
        b.rect(cx, y0, cw, y1 - y0, t.lane, t.lane_edge, radius=0.1, z=1)
        b.text(cx + 0.16, y1 - 0.2, title, size=9.8, weight="bold")
        b.text(cx + 0.16, y1 - 0.48, number, size=13, weight="bold", color=t.tag_ink)
        ix, iy, ih = cx + 0.22, 2.3, 0.74  # icon area: before at ix, after at ix + 1.25
        b.arrow([(ix + 0.98, iy + ih / 2), (ix + 1.17, iy + ih / 2)])
        if i == 0:  # a causal n x n matrix, then a few tiles along the diagonal
            b.cell(ix, iy, ih, ih, t.surface, edge=line, lw=PX)
            b.ax.add_patch(Polygon([(ix, iy + ih), (ix, iy), (ix + ih, iy)], closed=True, facecolor=gray,
                                   edgecolor="none", zorder=3))
            b.cell(ix + 1.25, iy, ih, ih, t.surface, edge=line, lw=PX)
            s = ih / 4  # the same triangle in 4 x 4 tiles: every tile is computed, one is held at a time
            for r in range(4):
                for c in range(r + 1):
                    held = (r, c) == (2, 1)
                    b.cell(ix + 1.25 + c * s + 0.015, iy + ih - (r + 1) * s + 0.015, s - 0.03, s - 0.03,
                           blue if held else t.tag_fill, edge="none" if held else line, lw=0.6 * PX)
            captions = ("stored for every head", "one tile held at a time")
        elif i == 1:  # positions x vocabulary, then the answer rows only
            b.cell(ix, iy, ih, ih, gray, edge=line, lw=PX)
            b.cell(ix + 1.25, iy, ih, ih, t.surface, edge=line, lw=PX)
            b.cell(ix + 1.25, iy, ih, 0.07, blue)
            captions = ("every position", "answer positions")
        else:  # 16 layers, all stored, then only the layer inputs
            n, sh = 16, ih / 16
            for k in range(n):
                b.cell(ix, iy + k * sh + 0.006, ih, sh - 0.012, gray)
                b.cell(ix + 1.25, iy + k * sh + 0.006, ih, sh - 0.012, t.surface, edge=line, lw=0.5 * PX)
                b.cell(ix + 1.25, iy + k * sh + 0.006, ih, 0.012, blue, z=4)
            captions = ("all 16 layers kept", "layer inputs only")
        for k, s in enumerate(captions):
            b.text(ix + k * 1.25 + ih / 2, iy - 0.11, s, size=7.8, ha="center", color=t.ink2)
        b.para(cx + 0.16, 2.0, body, cw - 0.32, size=8.3, color=t.ink)
    b.legend(0.25, 0.72, [(gray, None, "released code"), (blue, None, "with the change")])
    b.para(0.25, 0.55, "Three more switches (bf16 LoRA compute, encoder checkpointing, tiled MLP) reach 4.0 GiB. "
                       "The released code runs out of memory on a 141 GB H200 at 10,617 tokens; with every change "
                       "a 10-cycle history of 50,217 tokens needs 10.3 GiB.", 8.3, size=8.3)
    b.save(out)


# --------------------------------------------------------------------------- HPML B


def sparse_mask(theme: Theme, out: Path) -> None:
    from efficient_tslm.models import sparse

    b = Board(theme, 4.75, "Channel block-sparse attention: which query-key pairs are computed",
              "The mask of models/sparse.py on a small input: a 6-token header, 4 channels of a 3-token line and 9 "
              "series tokens,\na question and an answer, in blocks of 8 tokens (real inputs use 128). Rows are "
              "queries, columns are keys.")
    t = b.t
    runs = [(sparse.HEADER, -1, 6)]
    for c in range(4):
        runs += [(sparse.LINE, c, 3), (sparse.SERIES, c, 9)]
    runs += [(sparse.QUESTION, -1, 6), (sparse.ANSWER, -1, 4)]
    layout = sparse.layout_from_runs([runs])
    allow = sparse.allowed(layout)[0].numpy()
    kept, full = (m[0].numpy() for m in sparse.block_tables(layout, block=8))
    n, blk = allow.shape[0], 8
    side = 3.1
    ox, oy = 0.95, 0.35
    c = side / n

    def at(q, k):  # lower-left corner of the cell of query q, key k (query 0 at the top)
        return ox + k * c, oy + side - (q + 1) * c

    for i in range(n // blk):
        for j in range(n // blk):
            if not kept[i, j]:
                continue
            x, y = at(i * blk + blk - 1, j * blk)
            if full[i, j]:
                b.cell(x, y, blk * c, blk * c, t.accent, z=2)
            else:
                b.cell(x, y, blk * c, blk * c, t.tag_fill, z=2)
                for q in range(i * blk, (i + 1) * blk):
                    for k in range(j * blk, (j + 1) * blk):
                        if allow[q, k]:
                            b.cell(*at(q, k), c, c, t.accent, z=3)
    for k in range(0, n + 1, blk):  # block grid
        b.ax.plot([ox + k * c] * 2, [oy, oy + side], color=t.axis, lw=0.8 * PX, zorder=4)
        b.ax.plot([ox, ox + side], [oy + side - k * c] * 2, color=t.axis, lw=0.8 * PX, zorder=4)
    b.cell(ox, oy, side, side, "none", z=5, edge=t.box_edge, lw=PX)

    # token kinds along the left (queries) and the top (keys)
    spans, start = [], 0
    names = {sparse.HEADER: "header", sparse.QUESTION: "question", sparse.ANSWER: "answer"}
    for kind, ch, k in runs:
        name = names.get(kind, f"channel {ch + 1}")
        if spans and spans[-1][0] == name:
            spans[-1][2] += k
        else:
            spans.append([name, start, k])
        start += k
    for name, s, k in spans:
        y_mid = oy + side - (s + k / 2) * c
        b.ax.plot([ox - 0.06] * 2, [oy + side - s * c - 0.012, oy + side - (s + k) * c + 0.012], color=t.ink2,
                  lw=1.2 * PX, zorder=4)
        b.text(ox - 0.1, y_mid, name, size=8.0, ha="right", color=t.ink2)
        x_mid = ox + (s + k / 2) * c
        b.ax.plot([ox + s * c + 0.012, ox + (s + k) * c - 0.012], [oy + side + 0.06] * 2, color=t.ink2,
                  lw=1.2 * PX, zorder=4)
        short = {"header": "H", "question": "Q", "answer": "A"}.get(name, name.split()[-1])
        b.text(x_mid, oy + side + 0.14, short, size=8.0, ha="center", color=t.ink2)

    # legend, rules and the measured result
    rx = 4.45
    yl = 3.55
    for fill, label in ((t.accent, "block kept, every pair allowed: no masking work"),
                        (t.tag_fill, "block kept, masked inside (blue cells are computed)"),
                        (t.surface, "block skipped: never loaded or computed")):
        b.rect(rx, yl - 0.07, 0.14, 0.14, fill, t.box_edge if fill != t.accent else t.accent, radius=0.02, z=4)
        b.text(rx + 0.22, yl, label, size=8.3, color=t.ink)
        yl -= 0.25
    rules = ("The header, the question and the answer attend to every earlier token, as in dense attention.",
             "A channel's line and series tokens attend to the header and to earlier tokens of their own channel.",
             "Block tables come from the token layout; no full mask is built.")
    yr = 2.72
    for s in rules:
        b.text(rx, yr, "•", size=8.3, color=t.ink2, va="top")
        txt = b.para(rx + 0.14, yr, s, 3.85, size=8.3, color=t.ink2)
        yr -= self_height(b, txt) + 0.08

    b.text(rx, 1.42, "Real inputs: 33 channels, 128-token blocks, one H200", size=8.6, weight="bold")
    head = ("Tokens", "Blocks kept", "Kernel vs. SDPA")
    rows = (("5,646", "21.7%", "0.49×"), ("15,546", "8.6%", "0.89×"), ("30,396", "5.9%", "1.68×"),
            ("50,196", "5.2%", "2.39×"))
    cols = (rx, rx + 1.2, rx + 2.4)
    yt = 1.18
    for x, s in zip(cols, head):
        b.text(x, yt, s, size=8.0, color=t.ink2)
    b.ax.plot([rx, rx + 3.75], [yt - 0.11] * 2, color=t.axis, lw=PX, zorder=4)
    for r, row in enumerate(rows):
        for k, (x, s) in enumerate(zip(cols, row)):
            last = r == len(rows) - 1
            b.text(x, yt - 0.27 - r * 0.2, s, size=8.3, color=t.tag_ink if last and k == 2 else t.ink,
                   weight="bold" if last else "normal")
    b.save(out)


def self_height(b: Board, artist) -> float:
    return artist.get_window_extent(b.renderer).height / b.fig.dpi


# --------------------------------------------------------------------------- IBM


def _spark(b: Board, x, y, w, h, values, color, lw=1.3):
    v = np.asarray(values, dtype=float)
    xs = x + np.linspace(0, w, len(v))
    ys = y + (v - v.min()) / (np.ptp(v) or 1) * h
    b.ax.plot(xs, ys, color=color, lw=lw * PX, zorder=5, solid_capstyle="round")


def ibm(theme: Theme, out: Path) -> None:
    b = Board(theme, 5.2, "Why the model did not read the series, and what we changed",
              "Left: the released recipe on EngineMT-QA. Right: our runs on computed questions; orange marks "
              "our changes.")
    t, w = b.t, b.w
    top = 4.45
    b.rect(0.25, 0.15, 4.05, top - 0.15, t.lane, t.lane_edge, radius=0.1, z=1)
    b.rect(4.5, 0.15, 4.05, top - 0.15, t.lane, t.lane_edge, radius=0.1, z=1)
    b.text(0.42, top - 0.2, "Released recipe: the answer is in the text", size=9.8, weight="bold")
    b.text(4.67, top - 0.2, "Our runs: the answer must come from the series", size=9.8, weight="bold")
    rng = np.random.default_rng(3)
    wave = np.cumsum(rng.normal(0, 1, 60)) + 4 * np.sin(np.linspace(0, 3, 60))
    r1, rh = 3.3, 0.6
    rm = r1 + rh / 2

    def series_box(x):
        b.box(x, r1, 0.85, rh, "")
        _spark(b, x + 0.08, r1 + 0.1, 0.69, 0.3, wave, t.ink2)
        b.text(x + 0.06, r1 + rh + 0.09, "channel k", size=8.0, color=t.ink2)

    def bullets(x, y, items, width):
        for s in items:
            b.text(x, y, "•", size=8.0, color=t.ink2, va="top")
            txt = b.para(x + 0.14, y, s, width, size=8.0)
            y -= self_height(b, txt) + 0.05

    # left: the z-score sends mean and std to the text; the trained encoder gives one token for all
    series_box(0.42)
    b.box(1.5, r1, 0.95, rh, "z-score", "shape only")
    b.box(2.68, r1, 1.45, rh, "Encoder", "pos. embedding std 1")
    b.arrow([(1.27, rm), (1.5, rm)])
    b.arrow([(2.45, rm), (2.68, rm)])
    b.arrow([(3.405, r1), (3.405, 3.1)])
    for k in range(6):
        b.cell(2.84 + k * 0.2, 2.93, 0.14, 0.14, t.neutral)
    b.para(2.68, 2.8, "After training: the same tokens for every window (change 0.0003).", 1.45, size=8.0)
    b.arrow([(1.975, r1), (1.975, 2.62)], dashed=True)
    b.text(1.9, 2.95, "mean, std", size=8.0, ha="right", color=t.ink2)
    b.rect(0.42, 2.2, 2.13, 0.42, t.track, t.box_edge, radius=0.05)
    b.text(1.485, 2.41, "Channel k, mean 0.41, std 0.09:", size=7.8, ha="center", fontfamily=MONO, fit=1.98)
    b.arrow([(1.485, 2.2), (1.485, 1.95)])
    b.box(0.42, 1.35, 2.13, 0.6, "Llama-3.2-1B", "answers from the text")
    bullets(0.42, 1.08, ("Swap only the series: 99.2% of perception answers unchanged.",
                         "Swap the series and the text: −22.0 points on perception.",
                         "The position embedding is 77% of the encoder input's variance."), 3.65)

    # right: values as stored, a working encoder, the bypass and the condition residual
    series_box(4.67)
    b.box(5.75, r1, 1.2, rh, "Encoder", "pos. embedding std 0.02", kind="ibm")
    b.box(7.18, r1, 0.8, rh, "Projector")
    b.arrow([(5.52, rm), (5.75, rm)])
    b.arrow([(6.95, rm), (7.18, rm)])
    b.arrow([(7.98, rm), (8.175, rm)], head=False)
    b.plus(8.25, rm)
    b.text(8.25, rm + 0.2, "token", size=8.0, ha="center", color=t.ink2)
    r2 = 2.55
    b.text(4.67, r2 + 0.33, "Fix 1", size=9.0, weight="bold", color=w.ink)
    b.text(4.67, r2 + 0.13, "level bypass", size=8.0, color=w.ink)
    b.box(5.5, r2, 0.95, 0.5, "patch mean, std", kind="ibm", size=8.4)
    b.box(6.65, r2, 0.95, 0.5, "linear, from 0", kind="ibm", size=8.4)
    b.ax.add_patch(Circle((5.635, rm), 0.03, color=w.edge, zorder=6))
    b.arrow([(5.635, rm), (5.635, r2 + 0.5)], color=w.edge)
    b.arrow([(6.45, r2 + 0.25), (6.65, r2 + 0.25)], color=w.edge)
    b.arrow([(7.6, r2 + 0.25), (8.25, r2 + 0.25), (8.25, rm - 0.075)], color=w.edge)
    r3 = 1.68
    b.text(4.67, r3 + 0.33, "Fix 2", size=9.0, weight="bold", color=w.ink)
    b.text(4.67, r3 + 0.13, "condition", size=8.0, color=w.ink)
    b.text(4.67, r3 - 0.03, "residual", size=8.0, color=w.ink)
    b.box(5.5, r3, 0.95, 0.5, "flight condition", size=8.4)
    b.box(6.65, r3, 0.95, 0.5, "condition MLP", kind="ibm", size=8.4)
    b.arrow([(6.45, r3 + 0.25), (6.65, r3 + 0.25)])
    b.arrow([(7.125, r3 + 0.5), (7.125, r2)], color=w.edge)
    b.text(7.2, (r3 + 0.5 + r2) / 2, "residual mean, std", size=7.8, color=w.ink)
    b.para(4.67, 1.5, "Fix 1 adds each patch's mean and std, standardised on training data, through one linear "
                      "layer that starts at zero. Fix 2 also adds the mean and std of the patch's residual: the "
                      "channel minus its prediction from altitude, Mach, throttle and inlet temperature.", 3.7,
           size=8.0, color=t.ink)
    bullets(4.67, 0.62, ("Fix 1, 8 epochs: 0.694 → 0.980 (seed 0), 0.719 → 0.955 (seed 1).",
                         "Fix 2, 4 epochs: 0.931, but no more reliance on the asked channel."), 3.65)
    b.save(out)


def data(theme: Theme, out: Path) -> None:
    b = Board(theme, 4.55, "Fixing the data and the evaluation",
              "From the released EngineMT-QA split to questions that only the series can answer, and the checks "
              "every run gets.")
    t, w = b.t, b.w
    cw, gap, y0, y1 = 1.9, 0.233, 1.72, 3.82
    cards = [
        ("Released split", "base", [("101,565 / 42,477", "train / test pairs"),
                                    ("66.7%", "of test pairs also in training"),
                                    ("3,223", "windows on both sides")]),
        ("Clean split v1", "ibm", [("whole histories", "on one side"), ("115,221 / 28,821", "train / test pairs"),
                                   ("0", "windows on both sides")]),
        ("Computed questions", "ibm", [("level · highest · change", "answers computed from the series"),
                                       ("27,796 / 3,362", "train / test, test engines unseen"),
                                       ("0.279", "chance, pooled")]),
        ("Checks on the runs", "ibm", [("question-only model", "0.281: at chance"),
                                        ("mask the asked channel", "reads if accuracy drops ≥ 0.10"),
                                        ("shift a channel", "does the answer follow?")]),
    ]
    for i, (title, kind, rows) in enumerate(cards):
        x = 0.25 + i * (cw + gap)
        fill, edge, ink = b.colors(kind)
        b.rect(x, y0, cw, y1 - y0, fill if kind == "ibm" else t.lane, edge if kind == "ibm" else t.lane_edge,
               radius=0.1, z=1)
        b.text(x + 0.14, y1 - 0.2, title, size=9.8, weight="bold", color=ink if kind == "ibm" else t.ink)
        yy = y1 - 0.55
        for big, small in rows:
            b.text(x + 0.14, yy, big, size=9.4 if len(big) < 18 else 8.6, weight="bold", color=t.ink, fit=cw - 0.26)
            b.text(x + 0.14, yy - 0.19, small, size=8.0, color=t.ink2, fit=cw - 0.24)
            yy -= 0.55
        if i:
            b.arrow([(x - gap + 0.03, (y0 + y1) / 2), (x - 0.03, (y0 + y1) / 2)])
    b.text(0.25, 1.4, "The three question types, each about one 600-step window", size=9.4, weight="bold")
    rng = np.random.default_rng(7)
    pw = 2.62
    panels = [("level: which of four ranges holds the channel's mean?", "level"),
              ("highest: which of four channels is highest?", "highest"),
              ("change: does the mean fall, stay or rise?", "change")]
    for i, (caption, kind) in enumerate(panels):
        x, y, ph = 0.25 + i * (pw + 0.22), 0.5, 0.62
        b.rect(x, y, pw, ph, t.surface, t.lane_edge, radius=0.06)
        gx, gw, gy, gh = x + 0.14, pw - 0.28, y + 0.09, ph - 0.18
        if kind == "level":
            b.cell(gx, gy + gh / 2, gw, gh / 4, w.fill, z=2)
            for k in range(1, 4):
                b.ax.plot([gx, gx + gw], [gy + k * gh / 4] * 2, color=t.axis, lw=0.8 * PX, ls=(0, (2, 2)), zorder=3)
            v = 0.62 + 0.035 * np.cumsum(rng.normal(0, 0.45, 80))
            v = 0.625 + (v - v.mean()) * 0.09 / max(np.ptp(v), 1e-9)
            b.ax.plot(gx + np.linspace(0, gw, 80), gy + v * gh, color=w.edge, lw=1.3 * PX, zorder=4)
        elif kind == "highest":
            for k, level in enumerate((0.15, 0.4, 0.85, 0.55)):
                v = level + 0.03 * np.cumsum(rng.normal(0, 0.5, 80))
                b.ax.plot(gx + np.linspace(0, gw, 80), gy + np.clip(v, 0.02, 0.98) * gh,
                          color=w.edge if k == 2 else t.neutral, lw=(1.5 if k == 2 else 1.0) * PX, zorder=4)
        else:
            v = np.r_[0.3 + 0.03 * np.cumsum(rng.normal(0, 0.4, 40)), 0.7 + 0.03 * np.cumsum(rng.normal(0, 0.4, 40))]
            b.ax.plot(gx + np.linspace(0, gw, 80), gy + np.clip(v, 0.02, 0.98) * gh, color=w.edge, lw=1.3 * PX,
                      zorder=4)
            b.ax.plot([gx + gw / 2] * 2, [gy, gy + gh], color=t.axis, lw=0.8 * PX, ls=(0, (2, 2)), zorder=3)
        b.text(x, y - 0.13, caption, size=8.0, color=t.ink2, fit=pw)
    b.save(out)


# --------------------------------------------------------------------------- main

DIAGRAMS = {"architecture": architecture, "tokens": tokens, "memory": memory, "sparse_mask": sparse_mask,
            "ibm": ibm, "data": data}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=ROOT / "assets" / "diagrams")
    p.add_argument("--only", default="", help="comma-separated names from: " + ", ".join(DIAGRAMS))
    args = p.parse_args()
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    unknown = only - set(DIAGRAMS)
    if unknown:
        p.error(f"unknown diagrams: {', '.join(sorted(unknown))}")
    for name, draw in DIAGRAMS.items():
        if only and name not in only:
            continue
        for theme in (LIGHT, DARK):
            draw(theme, args.out / f"{name}_{theme.name}.png")


if __name__ == "__main__":
    main()
