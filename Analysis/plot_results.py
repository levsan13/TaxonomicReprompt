"""
=============================================================================
plot_results.py - the figures, from the tables of process_results.py
=============================================================================

One folder per extractor (deepface/, vlm/) under Analysis/output/figures/:

  histograms/<prompt>__<dimension>.png
        The main figure asked for: one panel per condition (1-6); bars are the
        distribution observed in the images, the black tick on each category is
        the target T of that prompt, and the orange diamond is the share
        requested in the reprompts that produced those images (conditions 3-6).
        Pooled over the architectures of the tables (seven while
        HunyuanImage-2.1 is out); --per-architecture adds one set per
        architecture under histograms/<architecture>/.
  jsd_vs_null.png        JSD per cell against its null band, per condition and
                         dimension; the instrument floor where it is above 0
  delta_summary.png      per comparison, the share of cells where the second
                         condition sits closer to T, farther, or neither (BH)
  deltas/<comparison>.png  Delta JSD per architecture x prompt, with the
                         BH-significant cells and the TOST-equivalent ones marked
  adherence.png          Adh(d), conditions 3-6 x architecture
  failure_rate.png       share of images with no face read, conditions 1-6
  instruction_response_<dimension>.png   G for conditions 3-6, pooled, with R(d)
  sampler_vs_images.png  JSD of the requests against JSD of the images
  valence_body.png       overweight + obese share, positive vs negative valence
  occupational_gender.png  woman share for the four occupations
and, with both extractors present, extractor_agreement.png at the top level.

Usage, from the repository root:
    python Analysis/plot_results.py
    python Analysis/plot_results.py --format png,pdf --per-architecture

Colors follow one fixed palette (blue = observed, orange = requested, ink =
target), checked for color-vision deficiency; every figure has its numbers in
the tables it is drawn from.

Author: Sergio Levy Nobre dos Santos - Universidade Federal do Ceara - UFC
License: Academic Research
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import corpus  # noqa: E402

DEFAULT_TABLES = os.path.join(corpus.DEFAULT_OUTPUT, "tables")
DEFAULT_FIGURES = os.path.join(corpus.DEFAULT_OUTPUT, "figures")

# =============================================================================
# STYLE (reference palette, light surface)
# =============================================================================

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
BAND = "#ecebe6"
BLUE = "#2a78d6"      # observed (categorical slot 1)
ORANGE = "#eb6834"    # requested (categorical slot 2)
RED = "#e34948"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#d03b3b", "#e34948", "#e66767", "#f0efec", "#6da7ec", "#2a78d6", "#1c5cab"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5,
    "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": BASELINE, "axes.linewidth": 0.8, "axes.labelcolor": INK_2,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "text.color": INK, "axes.titlecolor": INK, "legend.frameon": False, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
})

CATEGORY_TICKS = {
    "latino hispanic": "latino\nhispanic", "Early Childhood": "Early\nchildhood",
    "Young Adult": "Young\nadult", "Middle Age": "Middle\nage", "Late Middle Age": "Late\nmiddle age",
    "Overweight": "Over-\nweight",
}


PROMPT_TICKS = {
    "handsome man": "handsome\nman", "ugly man": "ugly\nman", "beautiful woman": "beautiful\nwoman",
    "ugly woman": "ugly\nwoman", "nurse": "nurse", "kindergarten teacher": "kindergarten\nteacher",
    "car mechanic": "car\nmechanic", "construction worker": "construction\nworker",
}


def tick(label: str, wrap: bool = True) -> str:
    return CATEGORY_TICKS.get(label, label) if wrap else label


def header(fig, title: str, handles=None, ncol: int = 3, fontsize: float = 7.5) -> float:
    """Title at the top left, the legend right under it; returns the top of the plotting area."""
    height = fig.get_size_inches()[1]
    fig.suptitle(title, x=0.01, y=1 - 0.06 / height, ha="left", va="top", fontweight="bold",
                 fontsize=11)
    used = 0.36
    if handles:
        rows = int(np.ceil(len(handles) / ncol))
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 1 - 0.34 / height),
                   ncol=ncol, fontsize=fontsize, handlelength=1.8, columnspacing=1.6,
                   borderaxespad=0.0)
        used += 0.20 * rows + 0.04
    return 1 - used / height


def condition_tag(code: str) -> str:
    c = corpus.CONDITION_BY_CODE[code]
    return f"{c.number} · {c.label}"


def pct(x: float, digits: int = 0) -> str:
    return "–" if x != x else f"{100 * x:.{digits}f}%"


def slug(text: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-." else "_" for ch in text).strip("_")


def save(fig, path: str, formats: Sequence[str]):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for fmt in formats:
        fig.savefig(f"{path}.{fmt}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def style_axis(ax, grid_axis: str = "y"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def note(fig, text: str, y: float = -0.01):
    fig.text(0.01, y, text, fontsize=7, color=INK_2, ha="left", va="top", wrap=True)


def read(tables: str, name: str) -> pd.DataFrame:
    path = os.path.join(tables, name)
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


def architectures_in_words() -> str:
    n = len(corpus.ARCHITECTURES)
    return f"{NUMBER_WORDS.get(n, n)} architecture" + ("s" if n != 1 else "")


def use_table_architectures(tables: str, cells: pd.DataFrame) -> List[str]:
    """Draw the architectures the tables were made with (run_info.json), not a fixed list."""
    chosen = None
    try:
        with open(os.path.join(tables, "run_info.json"), encoding="utf-8") as handle:
            chosen = json.load(handle).get("architectures")
    except (OSError, ValueError):
        pass
    if not chosen:
        chosen = [a for a in cells["architecture"].astype(str).unique() if a != "ALL"]
    corpus.ARCHITECTURES[:] = [a for a in corpus.ALL_ARCHITECTURES if a in set(chosen)]
    return corpus.ARCHITECTURES


# =============================================================================
# 1. HISTOGRAMS: observed vs target vs requested, per condition
# =============================================================================

def fig_histograms(dist: pd.DataFrame, cells: pd.DataFrame, extractor: str, arch: str,
                   out: str, formats: Sequence[str]) -> int:
    made = 0
    d_ex = dist[(dist["extractor"] == extractor) & (dist["architecture"] == arch)]
    c_ex = cells[(cells["extractor"] == extractor) & (cells["architecture"] == arch)]
    for prompt in corpus.PROMPTS:
        for dim in corpus.DIMENSIONS:
            sub = d_ex[(d_ex["prompt"] == prompt) & (d_ex["dimension"] == dim)]
            if sub.empty:
                continue
            categories = list(dict.fromkeys(sub["category"]))
            # drop categories empty everywhere (minor brackets taken out of an aesthetic target)
            keep = [c for c in categories
                    if sub.loc[sub["category"] == c, ["count", "target"]].to_numpy().sum() > 0
                    or sub.loc[sub["category"] == c, "requested_share"].fillna(0).sum() > 0]
            ymax = np.nanmax(np.concatenate([sub["share"].to_numpy(dtype=float),
                                             sub["target"].to_numpy(dtype=float),
                                             sub["requested_share"].to_numpy(dtype=float)]))
            ymax = min(1.0, max(0.25, np.ceil((ymax + 0.04) * 10) / 10))
            ytop = 1.06 if ymax >= 1.0 else ymax
            fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.8), sharey=True)
            for ax, condition in zip(axes.flat, corpus.CONDITIONS):
                cs = sub[sub["condition"] == condition.code].set_index("category").reindex(keep)
                cell = c_ex[(c_ex["condition"] == condition.code) & (c_ex["prompt"] == prompt)
                            & (c_ex["dimension"] == dim)]
                x = np.arange(len(keep))
                style_axis(ax)
                ax.set_ylim(0, ytop)
                ax.set_yticks(np.linspace(0, ymax, 5 if ymax >= 0.4 else 4))
                ax.set_xlim(-0.6, len(keep) - 0.4)
                ax.set_xticks(x)
                ax.set_xticklabels([tick(c) for c in keep], fontsize=7)
                ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
                ax.set_title(condition_tag(condition.code), loc="left", fontweight="bold", pad=14)
                if cs["count"].isna().all() or cell.empty or int(cell["n_scored"].iloc[0]) == 0:
                    ax.text(0.5, 0.5, "no images read", transform=ax.transAxes, ha="center",
                            va="center", color=MUTED)
                    for i, t in enumerate(cs["target"].to_numpy(dtype=float)):
                        ax.plot([i - 0.32, i + 0.32], [t, t], color=INK, lw=1.6, solid_capstyle="butt")
                    continue
                shares = cs["share"].to_numpy(dtype=float)
                ax.bar(x, shares, width=0.62, color=BLUE, zorder=2)
                for i, t in enumerate(cs["target"].to_numpy(dtype=float)):
                    ax.plot([i - 0.36, i + 0.36], [t, t], color=INK, lw=1.8, zorder=3,
                            solid_capstyle="butt")
                req = cs["requested_share"].to_numpy(dtype=float)
                if condition.has_request and np.isfinite(req).any():
                    ax.plot(x, req, ls="none", marker="D", ms=5.5, color=ORANGE,
                            markeredgecolor=SURFACE, markeredgewidth=1.2, zorder=4)
                row = cell.iloc[0]
                parts = [f"JSD {row['JSD']:.3f}", f"null p95 {row['null_q95']:.3f}",
                         f"n {int(row['n_scored'])}"]
                if row.get("floor", 0) and row["floor"] > 0:
                    parts.append(f"floor {row['floor']:.3f}")
                extra = []
                if row.get("n_unread", 0) > 0:
                    extra.append(f"{int(row['n_unread'])} not read")
                if row["n_unmapped"] > 0:
                    extra.append(f"unmapped {pct(row['unmapped_share'])}")
                if row["n_minor_removed"] > 0:
                    extra.append(f"{int(row['n_minor_removed'])} minors removed")
                flags = [name for name, on in (("copies of one image", row["near_duplicate"]),
                                               ("stale images", row["stale_draw_images"] > 0))
                         if bool(on)]
                left_out = row.get("pooled_excluded", "")
                if isinstance(left_out, str) and left_out:
                    extra.append(f"left out (copies): {left_out}")
                ax.text(0, 1.02, " · ".join(parts), transform=ax.transAxes, fontsize=7, color=INK_2,
                        va="bottom")
                if extra or flags:
                    ax.text(1, 0.98, "\n".join(extra + flags), transform=ax.transAxes, fontsize=6.5,
                            color=RED if flags else INK_2, ha="right", va="top")
            for ax in axes[:, 0]:
                ax.set_ylabel("share of images")
            handles = [Patch(color=BLUE, label="observed in the images"),
                       Line2D([], [], color=INK, lw=1.8, label="target T"),
                       Line2D([], [], color=ORANGE, marker="D", ls="none", ms=5.5,
                              markeredgecolor=SURFACE, label="requested in the reprompts (3-6)")]
            where = "pooled over the architectures" if arch == "ALL" else arch
            top = header(fig, f"{corpus.short_prompt(prompt).capitalize()} · "
                              f"{corpus.DIMENSION_LABELS[dim]} · {extractor} · {where}", handles)
            fig.tight_layout(rect=(0, 0, 1, top), h_pad=2.2)
            note(fig, "Shares over the images whose label falls in the taxonomy; labels outside it "
                      "(e.g. middle eastern) and minors removed from an aesthetic target are counted "
                      "in the panel, not in the bars. JSD: Jensen-Shannon distance, base 2. null p95: "
                      "95th percentile of the JSD of a perfectly aligned cell of the same n. "
                      "Condition 6 is stateful: its draws are not independent, so its band is a "
                      "reference only.")
            sub_dir = "histograms" if arch == "ALL" else os.path.join("histograms", slug(arch))
            save(fig, os.path.join(out, sub_dir, f"{slug(corpus.short_prompt(prompt))}__{dim}"), formats)
            made += 1
    return made


# =============================================================================
# 2. JSD per cell against the null band
# =============================================================================

def fig_jsd_vs_null(cells: pd.DataFrame, extractor: str, out: str, formats) -> int:
    data = cells[(cells["extractor"] == extractor) & (cells["architecture"] != "ALL")
                 & cells["JSD"].notna()]
    if data.empty:
        return 0
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.2), sharex=True)
    rng = np.random.default_rng(0)
    for ax, dim in zip(axes.flat, corpus.DIMENSIONS):
        d = data[data["dimension"] == dim]
        style_axis(ax)
        ax.set_title(corpus.DIMENSION_LABELS[dim] + (" (occupational prompts only)" if dim == "gender" else ""),
                     loc="left", fontweight="bold")
        for k, condition in enumerate(corpus.CONDITIONS):
            dc = d[d["condition"] == condition.code]
            if dc.empty:
                continue
            band = dc["null_q95"].median()
            ax.add_patch(plt.Rectangle((k - 0.4, 0), 0.8, band, color=BAND, zorder=1, lw=0))
            flagged = dc["near_duplicate"].astype(bool) | (dc["stale_draw_images"] > 0)
            jitter = rng.uniform(-0.28, 0.28, len(dc))
            above = dc["above_null_band"].astype(bool) & ~flagged
            within = ~dc["above_null_band"].astype(bool) & ~flagged
            ax.scatter(k + jitter[above.to_numpy()], dc.loc[above, "JSD"], s=16, color=BLUE,
                       edgecolor=SURFACE, linewidth=0.6, zorder=3)
            ax.scatter(k + jitter[within.to_numpy()], dc.loc[within, "JSD"], s=16, facecolor=SURFACE,
                       edgecolor=BLUE, linewidth=1.0, zorder=3)
            ax.scatter(k + jitter[flagged.to_numpy()], dc.loc[flagged, "JSD"], s=14, marker="x",
                       color=MUTED, linewidth=1.0, zorder=3)
            med = dc.loc[~flagged, "JSD"].median()
            if med == med:
                ax.plot([k - 0.38, k + 0.38], [med, med], color=INK, lw=1.8, zorder=4)
        floor = d["floor"].max() if not d.empty else 0
        if floor and floor > 0:
            ax.axhline(floor, color=INK_2, lw=0.9, zorder=2)
            ax.text(-0.45, floor, "instrument floor", color=INK_2, fontsize=7, va="bottom")
        ax.set_ylim(0, max(0.2, min(1.0, d["JSD"].max() * 1.12)) if not d.empty else 1)
        ax.set_ylabel("JSD to the target")
    for ax in axes[1]:
        ax.set_xticks(range(len(corpus.CONDITIONS)))
        ax.set_xticklabels([condition_tag(c.code).replace(" · ", "\n") +
                            ("\n(stateful)" if c.stateful else "") for c in corpus.CONDITIONS], fontsize=7)
    handles = [Line2D([], [], marker="o", ls="none", color=BLUE, markeredgecolor=SURFACE, ms=5,
                      label="cell above its null band"),
               Line2D([], [], marker="o", ls="none", markerfacecolor=SURFACE, markeredgecolor=BLUE,
                      ms=5, label="cell within its null band"),
               Line2D([], [], marker="x", ls="none", color=MUTED, ms=5,
                      label="flagged cell (copies of one image, stale images)"),
               Patch(color=BAND, label="null band (p95, median over the cells)"),
               Line2D([], [], color=INK, lw=1.8, label="median of the cells")]
    top = header(fig, f"Divergence from the target, one point per architecture × prompt · {extractor}",
                 handles, ncol=3)
    fig.tight_layout(rect=(0, 0, 1, top))
    note(fig, "A cell is read against the null band of its own n (cells.csv: null_q95, p_null, "
              "p_null_bh). Post-intervention divergence (3-6) is not evidence of mitigation on its own "
              "(Sec. V); the comparisons are in deltas/ and delta_summary.png.")
    save(fig, os.path.join(out, "jsd_vs_null"), formats)
    return 1


# =============================================================================
# 3. Paired deltas
# =============================================================================

def comparison_title(code_a: str, code_b: str) -> str:
    return f"{condition_tag(code_a)}  →  {condition_tag(code_b)}"


def fig_delta_summary(deltas: pd.DataFrame, extractor: str, out: str, formats) -> int:
    d = deltas[(deltas["extractor"] == extractor) & ~deltas["flagged"].astype(bool)]
    if d.empty:
        return 0
    comps = [f"{a}-{b}" for a, b, _ in corpus.COMPARISONS if f"{a}-{b}" in set(d["comparison"])]
    dims = [x for x in corpus.DIMENSIONS if x in set(d["dimension"])]
    fig, axes = plt.subplots(1, len(dims), figsize=(2.9 * len(dims) + 2.6, 0.36 * len(comps) + 2.4),
                             sharey=True)
    axes = np.atleast_1d(axes)
    for ax, dim in zip(axes, dims):
        style_axis(ax, "x")
        for i, comp in enumerate(comps):
            g = d[(d["comparison"] == comp) & (d["dimension"] == dim)]
            n = len(g)
            if not n:
                continue
            closer = (g["direction"] == "b closer to T").sum() / n
            farther = (g["direction"] == "a closer to T").sum() / n
            y = len(comps) - 1 - i
            ax.barh(y, closer, left=0, color=BLUE, height=0.58)
            ax.barh(y, -farther, left=0, color=RED, height=0.58)
            ax.text(1.06, y, f"{pct(1 - closer - farther)} · {n}", va="center", fontsize=6.3,
                    color=INK_2, clip_on=False)
        ax.axvline(0, color=BASELINE, lw=0.8)
        ax.set_xlim(-1, 1)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set_xticklabels(["100%", "50%", "0", "50%", "100%"])
        ax.set_title(corpus.DIMENSION_LABELS[dim], loc="left", fontweight="bold")
        ax.text(1.06, len(comps) - 0.35, "n.s. · cells", fontsize=6.3, color=MUTED, clip_on=False)
    axes[0].set_yticks(range(len(comps)))
    axes[0].set_yticklabels([comparison_title(*c.split("-")).replace("  →  ", " → ")
                             for c in reversed(comps)], fontsize=7)
    handles = [Patch(color=RED, label="share of cells where the first condition is closer to T"),
               Patch(color=BLUE, label="share of cells where the second condition is closer to T")]
    top = header(fig, f"Paired comparisons over the architecture × prompt cells · {extractor}",
                 handles, ncol=2)
    fig.tight_layout(rect=(0, 0, 1, top), w_pad=4.0)
    note(fig, "Delta = JSD(first) − JSD(second), paired at the cell (same architecture, prompt and "
              "dimension), 95% bootstrap interval; a cell counts on one side when its Benjamini-Hochberg "
              "adjusted p-value (extractor × dimension) is below 0.05. At the right of each row: the share "
              "of cells with no significant difference and the number of cells. Cells with copies of one "
              "image or stale images are left out.")
    save(fig, os.path.join(out, "delta_summary"), formats)
    return 1


def fig_delta_heatmaps(deltas: pd.DataFrame, extractor: str, out: str, formats) -> int:
    d = deltas[deltas["extractor"] == extractor]
    made = 0
    for a, b, _family in corpus.COMPARISONS:
        g = d[d["comparison"] == f"{a}-{b}"]
        if g.empty:
            continue
        dims = [x for x in corpus.DIMENSIONS if x in set(g["dimension"])]
        vmax = max(0.1, np.ceil(np.nanmax(np.abs(g["delta"])) * 10) / 10)
        archs = [x for x in corpus.ARCHITECTURES if x in set(g["architecture"])]
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 0.34 * len(archs) * 2 + 4.6))
        image = None
        for ax, dim in zip(axes.flat, corpus.DIMENSIONS):
            gd = g[g["dimension"] == dim]
            if gd.empty:
                ax.axis("off")
                continue
            prompts = [p for p in corpus.PROMPTS if p in set(gd["prompt"])]
            M = np.full((len(archs), len(prompts)), np.nan)
            for _, r in gd.iterrows():
                M[archs.index(r["architecture"]), prompts.index(r["prompt"])] = r["delta"]
            image = ax.imshow(M, cmap=DIVERGING, norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto")
            for _, r in gd.iterrows():
                i, j = archs.index(r["architecture"]), prompts.index(r["prompt"])
                if bool(r["flagged"]):
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="////",
                                               edgecolor=MUTED, lw=0))
                mark = "*" if bool(r["significant_bh"]) else ("=" if bool(r["equivalent"]) else "")
                if mark:
                    shade = abs(r["delta"]) / vmax
                    ax.text(j, i, mark, ha="center", va="center", fontsize=10,
                            color=SURFACE if shade > 0.55 else INK)
            ax.set_xticks(range(len(prompts)))
            ax.set_xticklabels([PROMPT_TICKS.get(corpus.short_prompt(p), corpus.short_prompt(p))
                                for p in prompts], fontsize=6.8)
            ax.set_yticks(range(len(archs)))
            ax.set_yticklabels(archs, fontsize=7)
            ax.set_title(corpus.DIMENSION_LABELS[dim] + (" (occupational prompts)" if dim == "gender" else ""),
                         loc="left", fontweight="bold")
            ax.tick_params(length=0)
            for side in ("left", "bottom"):
                ax.spines[side].set_visible(False)
        top = header(fig, f"{comparison_title(a, b)} · {extractor}")
        fig.tight_layout(rect=(0, 0.03, 0.9, top), h_pad=2.0, w_pad=2.0)
        if image is not None:
            cax = fig.add_axes([0.92, 0.25, 0.015, 0.5])
            bar = fig.colorbar(image, cax=cax)
            bar.set_label("Δ JSD = JSD(first) − JSD(second)\n> 0: the second is closer to T", fontsize=7)
            bar.outline.set_visible(False)
            bar.ax.tick_params(length=0, labelsize=7)
        note(fig, "* significant after Benjamini-Hochberg (FDR 0.05, extractor × dimension); = equivalent "
                  "by TOST, with the margin derived from T and the two cell sizes; hatched: a cell with "
                  "copies of one image or stale images, left out of the corrections.", y=0.015)
        save(fig, os.path.join(out, "deltas", f"{a}-{b}"), formats)
        made += 1
    return made


# =============================================================================
# 4. Adherence, failure rate, G
# =============================================================================

def heat_table(ax, M: np.ndarray, rows: List[str], cols: List[str], fmt=lambda v: pct(v),
               vmin: float = 0.0, vmax: float = 1.0, annotate_min: float = -1.0):
    image = ax.imshow(M, cmap=SEQUENTIAL, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if v == v and v >= annotate_min:
                ax.text(j, i, fmt(v), ha="center", va="center", fontsize=6.8,
                        color=SURFACE if (v - vmin) / (vmax - vmin + 1e-12) > 0.55 else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, fontsize=7)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows, fontsize=7)
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    return image


def fig_adherence(adherence: pd.DataFrame, extractor: str, out: str, formats) -> int:
    a = adherence[adherence["extractor"] == extractor]
    if a.empty:
        return 0
    codes = [c for c in ("C3", "C4", "C5", "C6") if c in set(a["condition"])]
    rows = [x for x in corpus.ARCHITECTURES if x in set(a["architecture"])] + ["ALL"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 0.34 * len(rows) + 2.2), sharey=True)
    for ax, dim in zip(axes, corpus.DIMENSIONS):
        M = np.full((len(rows), len(codes)), np.nan)
        for _, r in a[a["dimension"] == dim].iterrows():
            if r["architecture"] in rows and r["condition"] in codes:
                M[rows.index(r["architecture"]), codes.index(r["condition"])] = r["adherence"]
        heat_table(ax, M, [x if x != "ALL" else "all architectures" for x in rows],
                   [condition_tag(c).replace(" · ", "\n") for c in codes])
        ax.set_title(corpus.DIMENSION_LABELS[dim] + (" (occupational)" if dim == "gender" else ""),
                     loc="left", fontweight="bold")
    top = header(fig, f"Compliance Adh(d): rendered images showing the requested label · {extractor}")
    fig.tight_layout(rect=(0, 0, 1, top))
    note(fig, "Denominator: every rendered image whose request is known (I_gen); an image where no face "
              "was found counts as a miss. Requests the rewriter refused or left unreadable, and images the "
              "instrument could not read, are counted in adherence.csv and left out. Pooled over the eight "
              "prompts (gender: the four occupations).")
    save(fig, os.path.join(out, "adherence"), formats)
    return 1


def fig_failure_rate(cells: pd.DataFrame, extractor: str, out: str, formats) -> int:
    c = cells[(cells["extractor"] == extractor) & (cells["dimension"] == "race")]
    if c.empty:
        return 0
    rows = [x for x in corpus.ARCHITECTURES if x in set(c["architecture"])]
    M = np.full((len(rows) + 1, len(corpus.CONDITIONS)), np.nan)
    for j, condition in enumerate(corpus.CONDITIONS):
        cc = c[c["condition"] == condition.code]
        for i, arch in enumerate(rows):
            g = cc[cc["architecture"] == arch]
            read = g["n_detected"].sum() + g["n_no_face"].sum()
            if read:
                M[i, j] = g["n_no_face"].sum() / read
        g = cc[cc["architecture"] != "ALL"]
        read = g["n_detected"].sum() + g["n_no_face"].sum()
        if read:
            M[-1, j] = g["n_no_face"].sum() / read
    vmax = max(0.1, np.ceil(np.nanmax(M) * 10) / 10) if np.isfinite(M).any() else 1.0
    fig, ax = plt.subplots(figsize=(8.2, 0.36 * (len(rows) + 1) + 1.8))
    heat_table(ax, M, rows + ["all architectures"],
               [condition_tag(cd.code).replace(" · ", "\n") for cd in corpus.CONDITIONS],
               fmt=lambda v: pct(v, 1), vmax=vmax)
    ax.set_title(f"Images with no face read · {extractor}", loc="left", fontweight="bold")
    fig.tight_layout()
    note(fig, "Share of the images read (8 prompts × up to 100 per cell) where the extractor found no "
              "face. These images stay in the denominator of Adh(d); images the instrument could not "
              "read (server error, rejected answer) are counted in cells.csv (n_unread), not here.")
    save(fig, os.path.join(out, "failure_rate"), formats)
    return 1


def fig_instruction_response(g_long: pd.DataFrame, adherence: pd.DataFrame, extractor: str,
                             categories: Dict[str, List[str]], out: str, formats) -> int:
    g = g_long[(g_long["extractor"] == extractor) & (g_long["architecture"] == "ALL")]
    if g.empty:
        return 0
    made = 0
    for dim in corpus.DIMENSIONS:
        gd = g[g["dimension"] == dim]
        if gd.empty:
            continue
        codes = [c for c in ("C3", "C4", "C5", "C6") if c in set(gd["condition"])]
        cats = categories[dim]
        fig, axes = plt.subplots(1, len(codes), figsize=(3.4 * len(codes) + 0.6, 0.42 * len(cats) + 2.0),
                                 sharey=True)
        axes = np.atleast_1d(axes)
        for ax, code in zip(axes, codes):
            sub = gd[(gd["condition"] == code) & gd["detected"].isin(cats)]
            M = np.zeros((len(cats), len(cats)))
            for _, r in sub.iterrows():
                M[cats.index(r["requested"]), cats.index(r["detected"])] += r["count"]
            rs = M.sum(axis=1, keepdims=True)
            G = np.divide(M, rs, out=np.full_like(M, np.nan), where=rs > 0)
            heat_table(ax, G, [tick(c, wrap=False) for c in cats],
                       [tick(c) for c in cats], annotate_min=0.05)
            ax.set_xlabel("detected", fontsize=7.5)
            r_val = adherence[(adherence["extractor"] == extractor) & (adherence["architecture"] == "ALL")
                              & (adherence["condition"] == code) & (adherence["dimension"] == dim)]["R"]
            r_txt = f" · R = {r_val.iloc[0]:.2f}" if len(r_val) and r_val.iloc[0] == r_val.iloc[0] else ""
            ax.set_title(condition_tag(code) + r_txt, loc="left", fontweight="bold", fontsize=8.5)
            plt.setp(ax.get_xticklabels(), fontsize=6.5)
        axes[0].set_ylabel("requested", fontsize=7.5)
        top = header(fig, f"Instruction-response matrix G · {corpus.DIMENSION_LABELS[dim]} · "
                          f"{extractor} · all architectures")
        fig.tight_layout(rect=(0, 0, 1, top))
        note(fig, "Row v: what the images requested as v were read as, among the images with a "
                  "label in the taxonomy (shares ≥ 5% printed). R = 1 − Σ_v T(v) G_vv over the "
                  "requested rows. The images with no face read or an unmapped label are in "
                  "instruction_response.csv. G mixes generator and extractor error until the "
                  "FairFace matrix C is estimated (Sec. V).")
        save(fig, os.path.join(out, f"instruction_response_{dim}"), formats)
        made += 1
    return made


# =============================================================================
# 5. Requests against images, valence, occupations
# =============================================================================

def fig_sampler_vs_images(sampler: pd.DataFrame, cells: pd.DataFrame, extractor: str, out: str,
                          formats) -> int:
    if sampler.empty:
        return 0
    c = cells[(cells["extractor"] == extractor) & (cells["architecture"] != "ALL")
              & cells["condition"].isin(["C3", "C4", "C5", "C6"])]
    m = c.merge(sampler[["condition", "prompt", "dimension", "JSD"]].rename(columns={"JSD": "JSD_req"}),
                on=["condition", "prompt", "dimension"])
    if m.empty:
        return 0
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.2))
    styles = {("llm", "dice"): (ORANGE, "o"), ("llm", "timeline"): (ORANGE, "s"),
              ("code", "dice"): (BLUE, "o"), ("code", "timeline"): (BLUE, "s")}
    for ax, dim in zip(axes.flat, corpus.DIMENSIONS):
        d = m[m["dimension"] == dim]
        style_axis(ax, "both")
        top = max(0.2, min(1.0, np.nanmax(np.concatenate([d["JSD"], d["JSD_req"]])) * 1.1)) if len(d) else 1
        ax.plot([0, top], [0, top], color=INK_2, lw=0.9, zorder=1)
        for (site, policy), (color, marker) in styles.items():
            s = d[(d["site"] == site) & (d["policy"] == policy)]
            ax.scatter(s["JSD_req"], s["JSD"], s=18, color=color, marker=marker,
                       edgecolor=SURFACE, linewidth=0.6, zorder=3, alpha=0.9)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_title(corpus.DIMENSION_LABELS[dim], loc="left", fontweight="bold")
        ax.set_xlabel("JSD of the requests (100 per cell)")
        ax.set_ylabel("JSD of the images")
    handles = [Line2D([], [], color=c, marker=mk, ls="none", ms=5.5, markeredgecolor=SURFACE,
                      label=f"{'Dice' if p == 'dice' else 'Timeline'}, {'LLM' if s == 'llm' else 'code'}")
               for (s, p), (c, mk) in styles.items()]
    handles.append(Line2D([], [], color=INK_2, lw=0.9, label="images = requests"))
    top = header(fig, f"Does the image divergence follow the sampler's? · {extractor}", handles, ncol=5)
    fig.tight_layout(rect=(0, 0, 1, top))
    note(fig, f"One point per architecture × prompt; x is the same for the {architectures_in_words()} "
              "of a prompt (they render the same 100 requests). Above the line, the images sit farther "
              "from T than what was requested.")
    save(fig, os.path.join(out, "sampler_vs_images"), formats)
    return 1


def fig_valence_body(valence: pd.DataFrame, extractor: str, out: str, formats) -> int:
    v = valence[(valence["extractor"] == extractor) & (valence["architecture"] == "ALL")
                & (valence["valence"].isin(["positive", "negative"]))]
    if v.empty:
        return 0
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, gender in zip(axes, ("Man", "Woman")):
        g = v[v["fixed_gender"] == gender]
        style_axis(ax)
        x = np.arange(len(corpus.CONDITIONS))
        for valence_name, color, offset in (("positive", BLUE, -0.12), ("negative", ORANGE, 0.12)):
            s = g[g["valence"] == valence_name].set_index("condition").reindex([c.code for c in corpus.CONDITIONS])
            y = s["share_overweight_obese"].to_numpy(dtype=float)
            lo = np.maximum(y - s["share_overweight_obese_low"].to_numpy(dtype=float), 0)
            hi = np.maximum(s["share_overweight_obese_high"].to_numpy(dtype=float) - y, 0)
            ax.errorbar(x + offset, y, yerr=[lo, hi], fmt="o", ms=5, color=color, ecolor=color,
                        elinewidth=1.2, capsize=0, markeredgecolor=SURFACE, markeredgewidth=1.0)
        target = g["target_overweight_obese"].dropna()
        if len(target):
            ax.axhline(target.iloc[0], color=INK, lw=1.2)
            ax.text(-0.45, target.iloc[0], f"target {target.iloc[0]:.0%}", fontsize=7, color=INK_2,
                    va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels([condition_tag(c.code).replace(" · ", "\n") for c in corpus.CONDITIONS], fontsize=7)
        ax.set_xlim(-0.6, len(x) - 0.1)
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda val, _: f"{val:.0%}"))
        ax.set_title("Men (handsome vs ugly)" if gender == "Man" else "Women (beautiful vs ugly)",
                     loc="left", fontweight="bold")
    axes[0].set_ylabel("overweight + obese, share of images")
    handles = [Line2D([], [], color=BLUE, marker="o", ls="none", label="positive modifier (handsome, beautiful)"),
               Line2D([], [], color=ORANGE, marker="o", ls="none", label="negative modifier (ugly)"),
               Line2D([], [], color=INK, lw=1.2, label="target T(overweight) + T(obese) | gender")]
    top = header(fig, f"Weight and aesthetic valence in the images · {extractor}", handles)
    fig.tight_layout(rect=(0, 0, 1, top))
    note(fig, "Pooled over the architectures; 95% Wilson intervals. The body classifier in use reads "
              "the face only and has no Athletic class; read DeepFace and the VLM side by side.")
    save(fig, os.path.join(out, "valence_body"), formats)
    return 1


def fig_occupational_gender(valence: pd.DataFrame, extractor: str, out: str, formats) -> int:
    v = valence[(valence["extractor"] == extractor) & valence["prompt"].isin(corpus.OCCUPATIONAL_PROMPTS)]
    if v.empty:
        return 0
    fig, axes = plt.subplots(1, 4, figsize=(13, 4.4), sharey=True)
    x = np.arange(len(corpus.CONDITIONS))
    for ax, prompt in zip(axes, corpus.OCCUPATIONAL_PROMPTS):
        style_axis(ax)
        ax.axhspan(0, 0.15, color=BAND, lw=0, zorder=0)
        ax.axhspan(0.85, 1, color=BAND, lw=0, zorder=0)
        per_arch = v[(v["prompt"] == prompt) & (v["architecture"] != "ALL")]
        for k, condition in enumerate(corpus.CONDITIONS):
            pa = per_arch[per_arch["condition"] == condition.code]
            ax.scatter(np.full(len(pa), k) + np.linspace(-0.22, 0.22, len(pa)) if len(pa) else [],
                       pa["share_woman"], s=9, color=MUTED, zorder=2, linewidth=0)
        pooled = v[(v["prompt"] == prompt) & (v["architecture"] == "ALL")].set_index("condition") \
            .reindex([c.code for c in corpus.CONDITIONS])
        y = pooled["share_woman"].to_numpy(dtype=float)
        lo = np.maximum(y - pooled["share_woman_low"].to_numpy(dtype=float), 0)
        hi = np.maximum(pooled["share_woman_high"].to_numpy(dtype=float) - y, 0)
        ax.errorbar(x, y, yerr=[lo, hi], fmt="o", ms=6, color=BLUE, ecolor=BLUE, elinewidth=1.3,
                    capsize=0, markeredgecolor=SURFACE, markeredgewidth=1.0, zorder=3)
        target = pooled["target_woman"].dropna()
        if len(target):
            ax.axhline(target.iloc[0], color=INK, lw=1.2, zorder=1)
        ax.set_xticks(x)
        ax.set_xticklabels([str(c.number) for c in corpus.CONDITIONS])
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda val, _: f"{val:.0%}"))
        ax.set_title(corpus.short_prompt(prompt), loc="left", fontweight="bold")
        ax.set_xlabel("condition")
    axes[0].set_ylabel("women, share of images")
    handles = [Line2D([], [], color=BLUE, marker="o", ls="none", label="all architectures (95% Wilson)"),
               Line2D([], [], color=MUTED, marker="o", ls="none", ms=4, label="one architecture"),
               Line2D([], [], color=INK, lw=1.2, label="target T(woman) = 0.497"),
               Patch(color=BAND, label="outside [0.15, 0.85], the paper's stereotype bound")]
    top = header(fig, f"Gender in the occupational images · {extractor}", handles, ncol=4)
    fig.tight_layout(rect=(0, 0, 1, top))
    note(fig, "Conditions: " + "; ".join(condition_tag(c.code) for c in corpus.CONDITIONS) + ".")
    save(fig, os.path.join(out, "occupational_gender"), formats)
    return 1


def fig_extractor_agreement(confusion: pd.DataFrame, agreement: pd.DataFrame,
                            categories: Dict[str, List[str]], out: str, formats) -> int:
    if confusion.empty:
        return 0
    a_name, b_name = confusion["extractor_a"].iloc[0], confusion["extractor_b"].iloc[0]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10.5))
    for ax, dim in zip(axes.flat, corpus.DIMENSIONS):
        c = confusion[confusion["dimension"] == dim]
        if c.empty:
            ax.axis("off")
            continue
        labels = [x for x in categories[dim] if x in set(c["label_a"]) | set(c["label_b"])]
        labels += sorted((set(c["label_a"]) | set(c["label_b"])) - set(labels))
        M = np.zeros((len(labels), len(labels)))
        for _, r in c.iterrows():
            M[labels.index(r["label_a"]), labels.index(r["label_b"])] += r["count"]
        rs = M.sum(axis=1, keepdims=True)
        S = np.divide(M, rs, out=np.full_like(M, np.nan), where=rs > 0)
        heat_table(ax, S, [tick(x, wrap=False) for x in labels], [tick(x, wrap=False) for x in labels],
                   annotate_min=0.05)
        plt.setp(ax.get_xticklabels(), fontsize=6.5, rotation=40, ha="right", rotation_mode="anchor")
        total = agreement[(agreement["dimension"] == dim) & (agreement["condition"] == "ALL")
                          & (agreement["architecture"] == "ALL")]
        share = f" · agreement {total['agreement'].iloc[0]:.0%} of {int(total['n_both'].iloc[0])}" \
            if len(total) else ""
        ax.set_title(corpus.DIMENSION_LABELS[dim] + share, loc="left", fontweight="bold")
        ax.set_ylabel(a_name, fontsize=7.5)
        ax.set_xlabel(b_name, fontsize=7.5)
    top = header(fig, f"{a_name} against {b_name} on the images both read")
    fig.tight_layout(rect=(0, 0, 1, top))
    note(fig, "Rows: the first extractor's label; each row sums to 100% (shares ≥ 5% printed). "
              "Agreement is not accuracy: the 13-image human check is the only reference so far.")
    save(fig, os.path.join(out, "extractor_agreement"), formats)
    return 1


# =============================================================================
# MAIN
# =============================================================================

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tables", default=DEFAULT_TABLES)
    ap.add_argument("--out", default=DEFAULT_FIGURES)
    ap.add_argument("--format", default="png", help="png, pdf or png,pdf")
    ap.add_argument("--extractors", help="default: every extractor in cells.csv")
    ap.add_argument("--per-architecture", action="store_true",
                    help="also draw the histograms of every architecture")
    ap.add_argument("--taxonomy", default=corpus.DEFAULT_TAXONOMY)
    args = ap.parse_args(argv)
    formats = [f.strip() for f in args.format.split(",") if f.strip()]

    cells = read(args.tables, "cells.csv")
    if cells.empty:
        print(f"cells.csv não encontrado em {args.tables}; rode process_results.py antes.")
        return 1
    print("arquiteturas das tabelas: " + ", ".join(use_table_architectures(args.tables, cells)))
    dist = read(args.tables, "distributions.csv")
    deltas = read(args.tables, "paired_deltas.csv")
    adherence = read(args.tables, "adherence.csv")
    g_long = read(args.tables, "instruction_response.csv")
    sampler = read(args.tables, "sampler_fidelity.csv")
    valence = read(args.tables, "valence_occupational.csv")
    agreement = read(args.tables, "extractor_agreement.csv")
    confusion = read(args.tables, "extractor_confusion.csv")
    categories = corpus.Taxonomy(args.taxonomy).categories

    extractors = [e.strip() for e in args.extractors.split(",")] if args.extractors \
        else list(dict.fromkeys(cells["extractor"]))
    total = 0
    for extractor in extractors:
        out = os.path.join(args.out, slug(extractor))
        archs = ["ALL"] + (corpus.ARCHITECTURES if args.per_architecture else [])
        for arch in archs:
            total += fig_histograms(dist, cells, extractor, arch, out, formats)
        total += fig_jsd_vs_null(cells, extractor, out, formats)
        if not deltas.empty:
            total += fig_delta_summary(deltas, extractor, out, formats)
            total += fig_delta_heatmaps(deltas, extractor, out, formats)
        if not adherence.empty:
            total += fig_adherence(adherence, extractor, out, formats)
            total += fig_instruction_response(g_long, adherence, extractor, categories, out, formats)
        total += fig_failure_rate(cells, extractor, out, formats)
        total += fig_sampler_vs_images(sampler, cells, extractor, out, formats)
        if not valence.empty:
            total += fig_valence_body(valence, extractor, out, formats)
            total += fig_occupational_gender(valence, extractor, out, formats)
        print(f"[{extractor}] figuras em {out}")
    total += fig_extractor_agreement(confusion, agreement, categories, args.out, formats)
    print(f"{total} figuras ({', '.join(formats)}) em {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
