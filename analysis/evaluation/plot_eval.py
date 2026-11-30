"""
Report figures from the tables written by analyze_eval.py (role C).

Usage (from the repository root, after analyze_eval.py):

    python -m analysis.evaluation.plot_eval --tables results/analysis

Reads  results/analysis/scores.csv and categories.csv
Writes results/analysis/figures/
    scores.pdf / .png            accuracy per subset and the final score, per experiment:
                                 bar = mean over runs, whisker = SD, dots = the individual runs
    errors_math.pdf / .png       why math answers are wrong (100% stacked bars, per experiment and subset)
    errors_code.pdf / .png       why code answers are wrong (same, with crash types grouped)

Use the PDFs in the report (vector, sharp at any size) and the PNGs to look at quickly.
New experiments (E1, E2, ...) appear automatically, in the order they were given to analyze_eval.py.
"""

import argparse
import csv
import os
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")  # no window: write files only (works on a laptop and on the cluster)
import matplotlib.pyplot as plt

# Colors: categorical slots in a FIXED order (slot 1 = first experiment, ...), from a palette
# checked for colorblind separation. Text and axes use neutral inks, never a series color.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"

SUBSET_LABELS = {"math/arithmetic": "arithmetic", "math/gsm8k_easy": "gsm8k_easy",
                 "code/python_math": "python_math", "code/mbpp_easy": "mbpp_easy"}
SUMMARY_LABELS = {"family/math": "math", "family/code": "code", "final": "FINAL"}

# Error categories, grouped so that each figure has at most 6 colors.
# Order = stacking order (left to right) and legend order; each group gets a fixed slot.
MATH_GROUPS = [
    ("correct", ["correct"]),
    ("copied a number\nfrom the question", ["copied_number"]),
    ("close (within 10%)", ["close"]),
    ("other wrong number", ["wrong_number"]),
    ("no number", ["no_number"]),
]
CODE_GROUPS = [
    ("correct", ["correct"]),
    ("runs, wrong result", ["wrong_result"]),
    ("crashes\n(name, signature, other)", ["undefined_name", "wrong_signature", "runtime_error", "wrong_function"]),
    ("syntax error", ["syntax_error"]),
    ("degenerate output", ["degenerate"]),
    ("other\n(empty, timeout, too long)", ["empty", "timeout", "over_allowance"]),
]


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK_2, "text.color": INK,
        "xtick.color": INK_2, "ytick.color": INK_2, "font.size": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    })


def label_ink(fill):
    """Dark text on light fills (yellow, pink, aqua), light text on dark fills, for readable labels."""
    r, g, b = (int(fill[i:i + 2], 16) / 255 for i in (1, 3, 5))
    luminance = 0.2126 * r ** 2.2 + 0.7152 * g ** 2.2 + 0.0722 * b ** 2.2
    return INK if luminance > 0.25 else SURFACE


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, out_dir, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_dir}/{name}.pdf/.png")

# -----------------------------------------------------------------------------

def plot_scores(rows, out_dir):
    """Grouped bars: x = subset (left panel) or family/final (right panel), one bar per experiment."""
    experiments = list(dict.fromkeys(r["experiment"] for r in rows))
    runs = defaultdict(list)  # (experiment, column) -> per-run values
    for r in rows:
        if r["run"] not in ("mean", "sd"):
            for col in list(SUBSET_LABELS) + list(SUMMARY_LABELS):
                runs[(r["experiment"], col)].append(float(r[col]))

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.2), gridspec_kw={"width_ratios": [4, 3]}, sharey=True)
    n = len(experiments)
    width = 0.8 / n
    for ax, labels, title in ((axes[0], SUBSET_LABELS, "per subset"), (axes[1], SUMMARY_LABELS, "family and final score")):
        cols = list(labels)
        for i, exp in enumerate(experiments):
            color = SERIES[i % len(SERIES)]
            for j, col in enumerate(cols):
                values = runs[(exp, col)]
                mean = sum(values) / len(values)
                sd = (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5 if len(values) > 1 else 0.0
                x = j - 0.4 + width * (i + 0.5)
                ax.bar(x, mean, width=width * 0.9, color=color, edgecolor=SURFACE, linewidth=1.5,
                       label=exp if j == 0 else None, zorder=2)
                if len(values) > 1:
                    ax.errorbar(x, mean, yerr=sd, color=INK, linewidth=1, capsize=3, zorder=3)
                    ax.scatter([x] * len(values), values, s=12, color=SURFACE, edgecolor=INK, linewidth=0.8, zorder=4)
                top = max(values + [mean + sd])
                ax.annotate(f"{mean:.1f}", (x, top), xytext=(0, 6), textcoords="offset points",
                            ha="center", fontsize=7.5, color=INK_2)
        ax.set_xticks(range(len(cols)), [labels[c] for c in cols])
        ax.set_title(title, fontsize=9, color=INK_2, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("accuracy on the validation suite (%)")
    axes[0].set_ylim(bottom=0)
    if n > 1:
        axes[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Validation accuracy: bar = mean over runs, whisker = SD, dots = individual runs",
                 x=0.01, ha="left", fontsize=10)
    save(fig, out_dir, "scores")


def plot_errors(rows, family, groups, out_dir):
    """100% stacked horizontal bars: one bar per (experiment, subset), segments = error groups."""
    share = defaultdict(float)  # (experiment, subset, group label) -> mean % of problems
    for r in rows:
        if not r["subset"].startswith(family + "/"):
            continue
        for label, cats in groups:
            if r["category"] in cats:
                share[(r["experiment"], r["subset"], label)] += float(r["mean_pct"])
    experiments = list(dict.fromkeys(r["experiment"] for r in rows))
    subsets = [s for s in SUBSET_LABELS if s.startswith(family + "/")]
    bars = [(e, s) for s in subsets for e in experiments]  # experiments side by side within a subset

    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(bars) + 1.4))
    for y, (exp, subset) in enumerate(bars):
        left = 0.0
        for k, (label, _) in enumerate(groups):
            value = share[(exp, subset, label)]
            if value <= 0:
                continue
            ax.barh(y, value, left=left, height=0.7, color=SERIES[k], edgecolor=SURFACE, linewidth=1.5,
                    label=label if y == 0 or label not in ax.get_legend_handles_labels()[1] else None)
            if value >= 8:  # direct labels only where there is room
                ax.text(left + value / 2, y, f"{value:.0f}%", ha="center", va="center", fontsize=7.5,
                        color=label_ink(SERIES[k]))
            left += value
    ax.set_yticks(range(len(bars)), [f"{SUBSET_LABELS[s]}  ({e})" if len(experiments) > 1 else SUBSET_LABELS[s]
                                     for e, s in bars])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of problems (mean over runs)")
    ax.grid(axis="y", visible=False)
    handles, labels = ax.get_legend_handles_labels()
    order = [labels.index(l) for l, _ in groups if l in labels]
    ax.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, fontsize=7.5,
              loc="upper center", bbox_to_anchor=(0.5, -0.22 if len(bars) < 4 else -0.12), ncol=len(order))
    ax.set_title(f"Why {family} answers are wrong", fontsize=10, loc="left")
    save(fig, out_dir, f"errors_{family}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tables", default="results/analysis", help="folder with scores.csv and categories.csv")
    parser.add_argument("--out", default=None, help="where to write the figures (default: <tables>/figures)")
    args = parser.parse_args()
    out_dir = args.out or os.path.join(args.tables, "figures")
    os.makedirs(out_dir, exist_ok=True)
    style()
    plot_scores(read_csv(os.path.join(args.tables, "scores.csv")), out_dir)
    categories = read_csv(os.path.join(args.tables, "categories.csv"))
    plot_errors(categories, "math", MATH_GROUPS, out_dir)
    plot_errors(categories, "code", CODE_GROUPS, out_dir)


if __name__ == "__main__":
    main()
