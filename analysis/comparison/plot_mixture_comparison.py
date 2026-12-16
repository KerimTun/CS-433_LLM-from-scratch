"""Generate Phase 1 mixture figures from verified comparison CSVs."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from .analyze_mixture_stats import RECIPES, SOURCES


GROUPS = tuple(RECIPES)

SOURCE_LABELS = {
    "gsm8k": "GSM8K",
    "mbpp": "MBPP",
    "tinygsm": "TinyGSM",
    "tinygsm_big": "TinyGSM Big",
    "smoltalk": "SmolTalk",
    "metamathqa": "MetaMathQA",
    "magicoder": "Magicoder",
}


def read_csv(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def save(fig, folder, name):
    fig.tight_layout()
    for extension in ("png", "pdf"):
        path = folder / f"{name}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"Wrote: {path}")
    plt.close(fig)


def style(ax, ylabel, title):
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--comparison-dir",
        type=Path,
        required=True,
    )
    args = parser.parse_args()

    processed = args.comparison_dir / "processed"
    folder = args.comparison_dir / "figures/mixture_analysis"
    folder.mkdir(parents=True, exist_ok=True)

    mixture_rows = read_csv(
        processed / "mixture_comparison.csv"
    )
    score_rows = read_csv(
        processed / "experiment_group_summary.csv"
    )
    runs = read_csv(
        processed / "experiment_summary.csv"
    )

    mixtures = {
        row["experiment"]: row for row in mixture_rows
    }
    scores = {
        row["experiment"]: row for row in score_rows
    }

    assert len(mixture_rows) == len(score_rows) == 8
    assert set(mixtures) == set(scores) == set(GROUPS)
    assert len(runs) == 24
    assert len({r["run"] for r in runs}) == 24

    for group in GROUPS:
        assert int(scores[group]["records"]) == 3
        assert sum(
            r["experiment"] == group for r in runs
        ) == 3

    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    x = np.arange(len(GROUPS))

    # 04 — Full-mixture token composition
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bottom = np.zeros(len(GROUPS))

    for source in SOURCES:
        values = np.array([
            float(mixtures[g][f"{source}_token_share_pct"])
            for g in GROUPS
        ])

        ax.bar(
            x, values,
            bottom=bottom,
            label=SOURCE_LABELS[source],
        )
        bottom += values

    assert np.allclose(bottom, 100)

    ax.set_xticks(x, GROUPS)
    ax.set_ylim(0, 100)
    style(
        ax,
        "Rendered-token share (%)",
        "Configured SFT mixture composition",
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.10),
        ncol=4,
        frameon=False,
    )
    save(fig, folder, "04_token_composition")

    # 05 — Supervision density
    fig, ax = plt.subplots(figsize=(9, 4.8))

    density = [
        float(mixtures[g]["supervision_density_pct"])
        for g in GROUPS
    ]

    bars = ax.bar(x, density)
    ax.bar_label(bars, fmt="%.1f%%", padding=3)
    ax.set_xticks(x, GROUPS)
    ax.set_ylim(0, 100)

    style(
        ax,
        "Supervised / rendered tokens (%)",
        "Full-mixture supervision density",
    )
    save(fig, folder, "05_supervision_density")

    # 06 — Estimated padding
    fig, ax = plt.subplots(figsize=(9, 4.8))

    padding = [
        float(mixtures[g]["replay_padding_estimate_pct"])
        for g in GROUPS
    ]

    bars = ax.bar(x, padding)
    ax.bar_label(bars, fmt="%.2f%%", padding=3)
    ax.set_xticks(x, GROUPS)
    ax.set_ylim(0, max(padding) * 1.25)

    style(
        ax,
        "Estimated padding (%)",
        "Packing efficiency (simulation estimates)",
    )
    save(fig, folder, "06_padding_estimates")

    # 07 — Focused E2/E2b comparison
    fig, ax = plt.subplots(figsize=(9, 5))

    metrics = (
        "mbpp", "python_math", "arithmetic", "gsm8k"
    )
    labels = (
        "MBPP Easy", "Python Math",
        "Arithmetic", "GSM8K Easy"
    )

    positions = np.arange(len(metrics))
    width = 0.32

    for group, offset in (
        ("E2", -width / 2),
        ("E2b", width / 2),
    ):
        means = [
            float(scores[group][f"{m}_mean"])
            for m in metrics
        ]
        deviations = [
            float(scores[group][f"{m}_sd"])
            for m in metrics
        ]

        ax.bar(
            positions + offset,
            means,
            width,
            yerr=deviations,
            capsize=4,
            label=group,
            color={"E2": "tab:red", "E2b": "tab:purple"}[group],
            alpha=0.8,
        )

        group_runs = [
            r for r in runs if r["experiment"] == group
        ]

        for j, metric in enumerate(metrics):
            for k, run in enumerate(group_runs):
                ax.scatter(
                    positions[j] + offset + (k - 1) * 0.045,
                    float(run[metric]),
                    color="black",
                    s=12,
                    zorder=3,
                )

    ax.set_xticks(positions, labels)
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)

    style(
        ax,
        "Score (%)",
        "E2 vs. E2b: benchmark performance",
    )
    fig.text(
        0.5, 0.01,
        "Bars: means; error bars: sample SD; "
        "dots: individual runs (n=3).",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(bottom=0.15)
    save(fig, folder, "07_e2_e2b_benchmarks")

    # 08 — Supervision density versus final score
    fig, ax = plt.subplots(figsize=(8, 5.5))

    for group in GROUPS:
        density = float(
            mixtures[group]["supervision_density_pct"]
        )
        mean = float(scores[group]["final_mean"])
        sd = float(scores[group]["final_sd"])

        ax.errorbar(
            density, mean,
            yerr=sd,
            fmt="o",
            capsize=3,
        )

        ax.annotate(
            group,
            (density, mean),
            xytext=(6, 6),
            textcoords="offset points",
        )

    ax.set_xlabel("Full-mixture supervision density (%)")
    ax.margins(x=0.12, y=0.15)
    style(
        ax,
        "Mean final score",
        "Supervision density versus performance",
    )
    save(fig, folder, "08_supervision_vs_performance")

    print("PASS: Additional comparison figures generated.")


if __name__ == "__main__":
    main()
