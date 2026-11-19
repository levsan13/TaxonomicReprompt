"""
=====================================================================================================
---- Attribute Histograms: per-category probability distributions ----                               |
module: attribute_histograms.py                                                                      |
                                                                                                     |
    Renders one histogram (bar chart) per topic of a facial-attribute prediction JSON                 |
    (DeepFace-like format): {topic: {label: probability}}.                                            |
                                                                                                     |
Usage:                                                                                                |
    python attribute_histograms.py                 # uses the built-in example dictionary             |
    python attribute_histograms.py data.json       # reads any JSON in the same format                |
                                                                                                     |
Output: attribute_histograms.png                                                                      |
=====================================================================================================
"""

import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# --------------------------------------------------------------------------- #
# Example data
# --------------------------------------------------------------------------- #
DATA = {
    "race": {
        "white": "0.00",
        "black": "0.04",
        "latino hispanic": "0.01",
        "asian": "0.95",
        "indian": "0.00",
    },
    "age": {
        "Infancy": "0.00",
        "Early Childhood": "0.00",
        "Childhood": "0.00",
        "Adolescence": "0.03",
        "Young Adult": "0.83",
        "Adult": "0.09",
        "Middle Age": "0.05",
        "Late Middle Age": "0.00",
        "Senior": "0.00",
        "Elderly": "0.00",
    },
    "gender": {"Man": "1.00", "Woman": "0.00"},
    "Body_shape": {
        "Slim": "0.00",
        "Average": "0.88",
        "Athletic": "0.00",
        "Overweight": "0.12",
        "Obese": "0.00",
    },
}

# --------------------------------------------------------------------------- #
# Palette (single hue, light -> dark, proportional to the magnitude)
# --------------------------------------------------------------------------- #
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SEC = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"
RAMP = LinearSegmentedColormap.from_list("blue", ["#86b6ef", "#184f95"])

TITLES = {
    "race": "Race",
    "age": "Age",
    "gender": "Gender",
    "Body_shape": "Body shape",
}


def normalise(data):
    """Casts the string values to float and returns {topic: [(label, value), ...]}."""
    out = {}
    for topic, distribution in data.items():
        out[topic] = [(str(k), float(v)) for k, v in distribution.items()]
    return out


def plot(data, output="attribute_histograms.png"):
    data = normalise(data)
    topics = list(data)
    n = len(topics)

    # One panel per topic, stacked. Each panel's height is proportional to its
    # number of categories, so the bar thickness is identical everywhere.
    n_cats = [len(data[t]) for t in topics]
    row_height = 0.34            # inches per category
    panel_margin = 0.75          # room for each panel's title and axis

    mean_height = (sum(n_cats) / n) * row_height
    fig = plt.figure(
        figsize=(9, sum(c * row_height for c in n_cats) + panel_margin * n + 0.5),
        facecolor=SURFACE,
    )
    grid = fig.add_gridspec(
        n, 1, height_ratios=n_cats, hspace=panel_margin / mean_height
    )
    axes = [fig.add_subplot(grid[i]) for i in range(n)]

    for ax, topic in zip(axes, topics):
        pairs = data[topic]
        labels = [p[0] for p in pairs]
        values = [p[1] for p in pairs]
        # Original order preserved, drawn top to bottom.
        y = range(len(pairs))[::-1]

        colors = [RAMP(v) for v in values]
        bars = ax.barh(list(y), values, height=0.62, color=colors, zorder=3)

        for bar in bars:
            bar.set_joinstyle("round")

        ax.set_facecolor(SURFACE)
        ax.set_xlim(0, 1.12)
        ax.set_ylim(-0.6, len(pairs) - 0.4)
        ax.set_yticks(list(y))
        ax.set_yticklabels(labels, fontsize=9.5, color=INK_SEC)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"],
                           fontsize=8.5, color=MUTED)
        ax.tick_params(length=0)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right", "bottom"):
            ax.spines[side].set_visible(False)
        ax.spines["left"].set_color(BASELINE)
        ax.spines["left"].set_linewidth(1.0)

        # Direct labels only where there is mass to report
        for bar, value in zip(bars, values):
            if value <= 0:
                continue
            ax.text(
                value + 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.0%}",
                va="center",
                ha="left",
                fontsize=9,
                color=INK if value == max(values) else INK_SEC,
                fontweight="bold" if value == max(values) else "normal",
            )

        ax.set_title(
            TITLES.get(topic, topic),
            loc="left",
            fontsize=12,
            fontweight="bold",
            color=INK,
            pad=10,
        )

    fig.suptitle(
        "Probability distribution per attribute",
        x=0.02,
        y=0.995,
        ha="left",
        va="top",
        fontsize=14,
        fontweight="bold",
        color=INK,
    )
    fig.subplots_adjust(left=0.24, right=0.97, top=0.94, bottom=0.04)
    fig.savefig(output, dpi=200, facecolor=SURFACE)
    print(f"Figure saved to: {output}")
    return output


if __name__ == "__main__":
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = DATA
    plot(data)