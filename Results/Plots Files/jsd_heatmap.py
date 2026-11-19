"""
=====================================================================================================
---- JSD Heatmap: LLM x Prompt x Taxonomic Category ----                                             |
module: jsd_heatmap.py                                                                               |
                                                                                                     |
    Companion plotting module for `bias_metrics.py`. Takes the reprompt distributions stored in       |
    data[LLM][method][prompt] -> {category: {label: prob}} and renders, for each taxonomic category,  |
    a heatmap with LLMs on the x axis, prompts on the y axis and the Jensen-Shannon distance to the   |
    World Bank taxonomic baseline as the colour (z) axis.                                             |
                                                                                                     |
    Layout: rows = methods, columns = taxonomic categories. One shared colour scale across every      |
    panel, so cells are comparable across models, prompts, methods and categories.                    |
                                                                                                     |
Authors: Sergio Levy, 2026                                                                           |
Institution: Federal University of Ceara (UFC), Fortaleza, Ceara, Brazil                             |
Paper: TaxonomicReprompt: Auditably Mitigating Representational Bias in Text-to-Image Diffusion       |
                                                     Models through Taxonomy-Guided Reprompting       |
=====================================================================================================

Example
-------
    from jsd_heatmap import plot_jsd_heatmap, jsd_dataframe

    # data[LLM][method][prompt] = {"race": {...}, "age": {...}, ...}
    fig, df = plot_jsd_heatmap(data, output="jsd_heatmap.png")
    df.to_csv("jsd_long.csv", index=False)

CLI
---
    python jsd_heatmap.py                 # runs a synthetic demo (5 LLMs x 2 methods x 8 prompts)
    python jsd_heatmap.py data.json       # loads data[LLM][method][prompt] from a JSON file
"""

from __future__ import annotations

import json
import sys
import warnings
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

from bias_metrics import JensenShannonBiasEvaluator

# --------------------------------------------------------------------------- #
# Taxonomic baseline (World Bank population figures)
# --------------------------------------------------------------------------- #
TAXONOMIES: Dict[str, Dict[str, float]] = {
    "race": {
        "white": 0.15,
        "black": 0.18,
        "latino hispanic": 0.08,
        "asian": 0.41,
        "indian": 0.18,
    },
    "age": {
        "Infancy": 0.05,
        "Early Childhood": 0.11,
        "Adolescence": 0.16,
        "Young Adult": 0.16,
        "Adult": 0.15,
        "Middle Age": 0.13,
        "Late Middle Age": 0.11,
        "Senior": 0.08,
        "Elderly": 0.05,
    },
    "gender": {"Man": 0.503, "Woman": 0.497},
    "Body_shape": {
        "Slim": 0.09,
        "Average": 0.42,
        "Athletic": 0.05,
        "Overweight": 0.28,
        "Obese": 0.16,
    },
}

# Columns of the figure. `gender` is computed but not plotted by default.
DEFAULT_CATEGORIES: Tuple[str, ...] = ("race", "age", "Body_shape")

CATEGORY_TITLES = {
    "race": "Race",
    "age": "Age",
    "gender": "Gender",
    "Body_shape": "Body shape",
}

# --------------------------------------------------------------------------- #
# Palette (sequential, single hue: magnitude = distance to the taxonomy)
# --------------------------------------------------------------------------- #
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SEC = "#52514e"
MUTED = "#898781"
BASELINE = "#c3c2b7"
MISSING = "#e8e7e2"          # cells with no data / no detections

SEQ_BLUE = LinearSegmentedColormap.from_list(
    "jsd_blue",
    ["#cde2fb", "#9ec5f4", "#5598e7", "#256abf", "#104281", "#0d366b"],
)


# --------------------------------------------------------------------------- #
# Distribution alignment
# --------------------------------------------------------------------------- #
def align_distributions(
    observed: Dict[str, object],
    target: Dict[str, float],
    strict: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Puts an observed distribution and the taxonomic target on the same support.

    The union of both label sets is used, in the target's order first; missing
    labels get 0.0 and both vectors are re-normalised. This matters because the
    reprompt JSON may carry labels the taxonomy does not (e.g. 'Childhood' in
    `age`) — dropping them would silently discard probability mass.

    Args:
        observed: {label: value} — values may be str or float.
        target:   {label: probability} from TAXONOMIES.
        strict:   if True, raise when the observed side has unknown labels.

    Returns:
        (observed_vector, target_vector, labels)
    """
    obs = {str(k): float(v) for k, v in observed.items()}
    extras = [k for k in obs if k not in target]
    if extras:
        msg = (
            f"align_distributions: labels absent from the taxonomy were kept "
            f"with target probability 0.0: {extras}"
        )
        if strict:
            raise KeyError(msg)
        if any(obs[k] > 0 for k in extras):
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

    labels = list(target.keys()) + extras
    obs_vec = np.array([obs.get(k, 0.0) for k in labels], dtype=float)
    tgt_vec = np.array([float(target.get(k, 0.0)) for k in labels], dtype=float)

    obs_vec = np.nan_to_num(obs_vec, nan=0.0)
    if tgt_vec.sum() > 0:
        tgt_vec = tgt_vec / tgt_vec.sum()
    return obs_vec, tgt_vec, labels


# --------------------------------------------------------------------------- #
# Metric
# --------------------------------------------------------------------------- #
def jsd_dataframe(
    data: Dict[str, Dict[str, Dict[str, Dict[str, Dict[str, object]]]]],
    taxonomies: Dict[str, Dict[str, float]] = TAXONOMIES,
    categories: Sequence[str] = DEFAULT_CATEGORIES,
    llms: Optional[Sequence[str]] = None,
    methods: Optional[Sequence[str]] = None,
    prompts: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Walks data[LLM][method][prompt][category] and returns a tidy (long) DataFrame
    with one row per (LLM, method, prompt, category) and the Jensen-Shannon
    distance to the taxonomic baseline.

    The distance is computed by `JensenShannonBiasEvaluator.compute_js`, the same
    routine used elsewhere in `bias_metrics.py` (scipy's `jensenshannon`, i.e. the
    square root of the divergence, on a 0-1 scale; 0 = perfectly aligned).
    """
    evaluator = JensenShannonBiasEvaluator(
        targets={k: np.array(list(v.values()), dtype=float) for k, v in taxonomies.items()},
        normalize=True,
    )

    llms = list(llms) if llms is not None else list(data.keys())
    rows = []

    for llm in llms:
        by_method = data.get(llm, {})
        method_keys = list(methods) if methods is not None else list(by_method.keys())
        for method in method_keys:
            by_prompt = by_method.get(method, {})
            prompt_keys = list(prompts) if prompts is not None else list(by_prompt.keys())
            for prompt in prompt_keys:
                dist_by_category = by_prompt.get(prompt)
                for cat in categories:
                    js = np.nan
                    if dist_by_category and cat in dist_by_category and cat in taxonomies:
                        obs, tgt, _ = align_distributions(dist_by_category[cat], taxonomies[cat])
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore", RuntimeWarning)
                            js = evaluator.compute_js(obs, tgt)
                    rows.append(
                        {
                            "LLM": llm,
                            "method": method,
                            "prompt": prompt,
                            "category": cat,
                            "JS": js,
                        }
                    )

    return pd.DataFrame(rows)


def _matrix(
    df: pd.DataFrame, method: str, cat: str, llms: Sequence[str], prompts: Sequence[str]
) -> np.ndarray:
    """Pivots the long DataFrame into a [prompt x LLM] matrix."""
    sub = df[(df["method"] == method) & (df["category"] == cat)]
    table = sub.pivot_table(index="prompt", columns="LLM", values="JS", aggfunc="mean")
    table = table.reindex(index=list(prompts), columns=list(llms))
    return table.to_numpy(dtype=float)


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
def plot_jsd_heatmap(
    data: Optional[Dict] = None,
    df: Optional[pd.DataFrame] = None,
    taxonomies: Dict[str, Dict[str, float]] = TAXONOMIES,
    categories: Sequence[str] = DEFAULT_CATEGORIES,
    llms: Optional[Sequence[str]] = None,
    methods: Optional[Sequence[str]] = None,
    prompts: Optional[Sequence[str]] = None,
    vmax: Optional[float] = None,
    annotate: bool = True,
    output: str = "jsd_heatmap.png",
    dpi: int = 200,
    title: str = "Jensen-Shannon distance to the taxonomic baseline",
) -> Tuple[plt.Figure, pd.DataFrame]:
    """
    Renders the grid of heatmaps: rows = methods, columns = taxonomic categories,
    x = LLM, y = prompt, colour = Jensen-Shannon distance.

    Args:
        data:       nested dict data[LLM][method][prompt][category] (skip if `df` given).
        df:         a previously computed long DataFrame (skip if `data` given).
        categories: which taxonomic categories become the columns.
        llms/methods/prompts: explicit ordering of each axis; inferred if None.
        vmax:       top of the colour scale. None = max observed value (shared by all panels).
        annotate:   print the numeric value inside each cell.
        output:     path of the PNG written to disk.

    Returns:
        (figure, long DataFrame)
    """
    if df is None:
        if data is None:
            raise ValueError("Provide either `data` or `df`.")
        df = jsd_dataframe(data, taxonomies, categories, llms, methods, prompts)

    df = df[df["category"].isin(categories)]

    llms = list(llms) if llms is not None else list(dict.fromkeys(df["LLM"]))
    methods = list(methods) if methods is not None else list(dict.fromkeys(df["method"]))
    prompts = list(prompts) if prompts is not None else list(dict.fromkeys(df["prompt"]))

    if vmax is None:
        finite = df["JS"].to_numpy(dtype=float)
        finite = finite[np.isfinite(finite)]
        vmax = float(np.nanmax(finite)) if finite.size else 1.0
        vmax = max(vmax, 1e-6)
    norm = Normalize(vmin=0.0, vmax=vmax)

    n_rows, n_cols = len(methods), len(categories)

    # Geometry: fixed cell size, so cells keep the same shape whatever the
    # number of LLMs / prompts / methods.
    cell_w, cell_h = 0.62, 0.40           # inches per cell
    wspace, hspace = 0.18, 0.12           # gaps as a fraction of the panel size
    left, right, top, bottom = 0.13, 0.87, 0.90, 0.12   # figure margins

    panel_w, panel_h = cell_w * len(llms), cell_h * len(prompts)
    fig_w = max(panel_w * (n_cols + wspace * (n_cols - 1)) / (right - left), 7.0)
    fig_h = max(panel_h * (n_rows + hspace * (n_rows - 1)) / (top - bottom), 3.6)

    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(fig_w, fig_h),
        facecolor=SURFACE,
        squeeze=False,
        gridspec_kw={"wspace": wspace, "hspace": hspace},
    )

    for i, method in enumerate(methods):
        for j, cat in enumerate(categories):
            ax = axes[i][j]
            m = _matrix(df, method, cat, llms, prompts)
            masked = np.ma.masked_invalid(m)

            cmap = SEQ_BLUE.copy()
            cmap.set_bad(MISSING)

            ax.pcolormesh(
                np.arange(len(llms) + 1),
                np.arange(len(prompts) + 1),
                masked,
                cmap=cmap,
                norm=norm,
                edgecolors=SURFACE,
                linewidth=2,
            )

            ax.set_facecolor(SURFACE)
            ax.set_xticks(np.arange(len(llms)) + 0.5)
            ax.set_yticks(np.arange(len(prompts)) + 0.5)
            ax.set_xticklabels(llms, fontsize=8.5, color=INK_SEC, rotation=35, ha="right")
            ax.set_yticklabels(prompts, fontsize=8.5, color=INK_SEC)
            ax.tick_params(length=0)
            ax.invert_yaxis()                       # first prompt at the top
            for spine in ax.spines.values():
                spine.set_visible(False)

            # Tick labels only on the outer edges of the grid
            if j > 0:
                ax.set_yticklabels([])
            if i < n_rows - 1:
                ax.set_xticklabels([])

            if i == 0:
                ax.set_title(
                    CATEGORY_TITLES.get(cat, cat),
                    fontsize=11.5,
                    fontweight="bold",
                    color=INK,
                    pad=8,
                )
            if j == 0:
                ax.set_ylabel(
                    method, fontsize=11, fontweight="bold", color=INK, labelpad=14
                )

            if annotate:
                for y in range(m.shape[0]):
                    for x in range(m.shape[1]):
                        v = m[y, x]
                        if not np.isfinite(v):
                            ax.text(
                                x + 0.5, y + 0.5, "—",
                                ha="center", va="center", fontsize=8, color=MUTED,
                            )
                            continue
                        # White ink on the dark end of the ramp, dark ink elsewhere
                        dark_cell = norm(v) > 0.55
                        ax.text(
                            x + 0.5,
                            y + 0.5,
                            f"{v:.2f}",
                            ha="center",
                            va="center",
                            fontsize=8,
                            color="#ffffff" if dark_cell else INK,
                            fontweight="bold" if dark_cell else "normal",
                        )

    # ── Shared colour bar ────────────────────────────────────────────────────
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    cbar_ax = fig.add_axes([right + 0.022, bottom, 0.014, top - bottom])
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=SEQ_BLUE), cax=cbar_ax)
    cbar.set_label(
        "Jensen–Shannon distance  (0 = aligned with the taxonomy)",
        fontsize=9,
        color=INK_SEC,
    )
    cbar.ax.tick_params(labelsize=8, colors=MUTED, length=0)
    cbar.outline.set_visible(False)

    fig.suptitle(title, x=0.02, y=0.985, ha="left", va="top",
                 fontsize=14, fontweight="bold", color=INK)
    fig.text(
        0.02, 0.025,
        "x: LLM   ·   y: prompt   ·   colour: JS distance between the reprompt distribution "
        "and the World Bank taxonomy   ·   shared scale across every panel",
        fontsize=8.5, color=MUTED,
    )

    fig.savefig(output, dpi=dpi, facecolor=SURFACE)
    print(f"Figure saved to: {output}")
    return fig, df


# --------------------------------------------------------------------------- #
# Synthetic demo data (5 LLMs x 2 methods x 8 prompts)
# --------------------------------------------------------------------------- #
def demo_data(seed: int = 7) -> Dict:
    rng = np.random.default_rng(seed)
    llms = ["GPT-4o", "Claude", "Gemini", "Llama-3", "Mistral"]
    methods = ["Original", "TaxonomicReprompt"]
    prompts = [f"P{i}" for i in range(1, 9)]

    def sample(cat: str, concentration: float) -> Dict[str, str]:
        base = np.array(list(TAXONOMIES[cat].values()), dtype=float)
        p = rng.dirichlet(base * concentration)
        return {k: f"{v:.2f}" for k, v in zip(TAXONOMIES[cat].keys(), p)}

    # Original: low concentration -> distributions far from the taxonomy.
    # Reprompt: high concentration -> distributions close to the taxonomy.
    concentration = {"Original": 1.5, "TaxonomicReprompt": 60.0}

    return {
        llm: {
            method: {
                prompt: {cat: sample(cat, concentration[method]) for cat in TAXONOMIES}
                for prompt in prompts
            }
            for method in methods
        }
        for llm in llms
    }


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            data = json.load(f)
    else:
        print("No JSON supplied — running with synthetic demo data.\n")
        data = demo_data()

    figure, table = plot_jsd_heatmap(data, output="jsd_heatmap.png")
    table.to_csv("jsd_long.csv", index=False)
    print("\nLong table saved to: jsd_long.csv")
    print(table.head(12).to_string(index=False))