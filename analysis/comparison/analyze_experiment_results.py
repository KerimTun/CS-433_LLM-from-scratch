#!/usr/bin/env python3
"""Compare recorded SFT evaluations without modifying raw evidence.

Run: python analyze_experiment_results.py --comparison-dir "$COMPARISON"
Requires Python 3.9+ and matplotlib for PNGs (use --no-plots for CSVs only).
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

# One canonical evaluation file per recorded run. Do not double-count
# E0's results.json or include intermediate checkpoints in this comparison.
RUNS = {
    "E0": {
        "e0_baseline": "official/e0_baseline.json",
        "e0_rerun": "official/e0_rerun.json",
        "e0_rerun2": "official/e0_rerun2.json",
    },
    "E1": {
        "e1_math": "e1_math/results.json",
        "e1_math_run2": "e1_math_run2/results.json",
        "e1_math_run3": "e1_math_run3/results.json",
    },
    "E1b": {
        "e1b_half": "e1b_half/results.json",
        "e1b_half_run2": "e1b_half_run2/results.json",
        "e1b_half_run3": "e1b_half_run3/results.json",
    },
    "E2": {
        "e2_code": "e2_code/evaluation.json",
        "e2_code_run2": "e2_code_run2/evaluation.json",
        "e2_code_run3": "e2_code_run3/evaluation.json",
    },
    "E2b": {
        "e2b_code": "e2b_code/evaluation.json",
        "e2b_code_run2": "e2b_code_run2/evaluation.json",
        "e2b_code_run3": "e2b_code_run3/evaluation.json",
    },
    "E3": {
        "e3_mathcode": "e3_mathcode/results.json",
        "e3_mathcode_run2": "e3_mathcode_run2/results.json",
        "e3_mathcode_run3": "e3_mathcode_run3/results.json",
    },
    "E4": {
        "e4_tinygsm": "e4_tinygsm/results.json",
        "e4_tinygsm_run2": "e4_tinygsm_run2/results.json",
        "e4_tinygsm_run3": "e4_tinygsm_run3/results.json",
    },
    "E5": {
        "e5_hybrid": "e5_hybrid/results.json",
        "e5_hybrid_run2": "e5_hybrid_run2/results.json",
        "e5_hybrid_run3": "e5_hybrid_run3/results.json",
    },
}
SUBSETS = {
    "mbpp": ("code/mbpp_easy", 91),
    "python_math": ("code/python_math", 200),
    "arithmetic": ("math/arithmetic", 200),
    "gsm8k": ("math/gsm8k_easy", 147),
}
METRICS = [*SUBSETS, "code", "math", "final"]
LABELS = {
    "mbpp": "MBPP Easy", "python_math": "Python Math",
    "arithmetic": "Arithmetic", "gsm8k": "GSM8K Easy",
    "code": "Code", "math": "Math", "final": "Final score",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def read_results(raw):
    """Read exact JSON scores, checking recorded compatibility first."""
    reference = load_json(raw / RUNS["E0"]["e0_baseline"])
    rows = []
    for group, runs in RUNS.items():
        for run, relative_path in runs.items():
            result = load_json(raw / relative_path)
            summary = result["summary"]
            for key in ("config", "suite", "budget"):
                require(result[key] == reference[key],
                        f"{run}: {key} differs from E0 baseline")
            require(summary["num_problems"] == 638,
                    f"{run}: unexpected problem count")
            require(set(summary["subsets"]) == {s for s, _ in SUBSETS.values()},
                    f"{run}: unexpected benchmark subsets")
            scores = {}
            for name, (key, n) in SUBSETS.items():
                subset = summary["subsets"][key]
                require(subset["n"] == n, f"{run}: wrong size for {key}")
                scores[name] = subset["accuracy"]
                require(math.isfinite(scores[name]) and 0 <= scores[name] <= 1,
                        f"{run}: invalid accuracy for {key}")
                require(math.isclose(scores[name] * n, round(scores[name] * n),
                                     abs_tol=1e-8),
                        f"{run}: non-integral correct count for {key}")
            scores.update(code=summary["families"]["code"],
                          math=summary["families"]["math"],
                          final=summary["final_score"])
            expected = {
                "code": mean([scores["mbpp"], scores["python_math"]]),
                "math": mean([scores["arithmetic"], scores["gsm8k"]]),
                "final": mean(scores[k] for k in SUBSETS),
            }
            for key, value in expected.items():
                require(math.isclose(scores[key], value, rel_tol=1e-9, abs_tol=1e-12),
                        f"{run}: inconsistent macro-averaged {key} score")
            rows.append({"experiment": group, "run": run,
                         "model": result["model"], "source": relative_path,
                         **{key: 100 * value for key, value in scores.items()}})
    return rows


def aggregate(rows):
    """Mean and SAMPLE SD (n-1) across recorded results, not confidence intervals."""
    groups = []
    for group in RUNS:
        records = [row for row in rows if row["experiment"] == group]
        n = len(records)
        entry = {"experiment": group, "records": n}
        for metric in METRICS:
            values = [row[metric] for row in records]
            entry[f"{metric}_mean"] = mean(values)
            # None becomes an empty CSV cell; a single record has unknown SD.
            entry[f"{metric}_sd"] = stdev(values) if n > 1 else None
        groups.append(entry)
    return groups


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_results(rows, groups):
    print("Recorded scores (0-100 scale)")
    print(f"{'Run':<20}" + "".join(f"{LABELS[k]:>13}" for k in METRICS))
    for row in rows:
        print(f"{row['run']:<20}" + "".join(f"{row[k]:>13.2f}" for k in METRICS))
    print("\nDescriptive mean ± sample SD")
    print(f"{'Experiment':<12}{'Records':>8}{'Code':>20}{'Math':>20}{'Final':>20}")
    for group in groups:
        cells = []
        for metric in ("code", "math", "final"):
            avg = group[f"{metric}_mean"]
            sd = group[f"{metric}_sd"]
            cells.append(f"{avg:.2f} ± {sd:.2f}" if sd is not None
                         else f"{avg:.2f} (SD N/A)")
        print(f"{group['experiment']:<12}{group['records']:>8}"
              + "".join(f"{cell:>20}" for cell in cells))
    print("\nAll recorded config, suite, budget, subset sizes and score formulas match/check out.")
    print("These checks do not prove independent training repetitions or historical provenance.")


def make_figures(rows, groups, folder):
    import matplotlib
    matplotlib.use("Agg")  # Works on Debian and headless cluster environments.
    import matplotlib.pyplot as plt

    def save(fig, ax, title, filename, ylabel):
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        fig.text(0.5, 0.015, "Bars: means; dots: recorded runs; error bars: sample SD. "
                 "Three recorded runs per configuration.", ha="center", fontsize=9)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(folder / filename, dpi=300, bbox_inches="tight")
        fig.savefig(
            folder / Path(filename).with_suffix(".pdf"),
            bbox_inches="tight"
        )
        plt.close(fig)

    # Figure 1: final score by experiment, with individual recorded scores.
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, group in enumerate(groups):
        avg, sd = group["final_mean"], group["final_sd"]
        bar = ax.bar(i, avg, width=0.62, alpha=0.75,
                     yerr=sd, capsize=5 if sd is not None else 0)
        vals = [r["final"] for r in rows if r["experiment"] == group["experiment"]]
        offsets = [0] if len(vals) == 1 else [0.10 * (j - (len(vals)-1)/2) for j in range(len(vals))]
        ax.scatter([i + d for d in offsets], vals, color=bar[0].get_facecolor(),
                   edgecolors="black", zorder=3, s=28)
    ax.set_xticks(range(len(groups)), [f"{g['experiment']}\n(n={g['records']})" for g in groups])
    save(fig, ax, "Final score by SFT configuration", "01_final_scores.png", "Official score (0–100)")

    # Figures 2 and 3: family and subset means on a common percentage scale.
    for metrics, title, filename in [
        (["code", "math"], "Code and math family scores", "02_family_scores.png"),
        (list(SUBSETS), "Individual benchmark scores", "03_subset_scores.png"),
    ]:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        width = min(0.18, 0.8 / len(groups))
        for i, group in enumerate(groups):
            label = group["experiment"]
            positions = [j + (i - (len(groups)-1)/2) * width for j in range(len(metrics))]
            bars = ax.bar(positions, [group[f"{m}_mean"] for m in metrics],
                          width=width, label=f"{label} (n={group['records']})", alpha=0.75)
            for j, (pos, metric) in enumerate(zip(positions, metrics)):
                sd = group[f"{metric}_sd"]
                if sd is not None:
                    ax.errorbar(pos, group[f"{metric}_mean"], yerr=sd,
                                fmt="none", ecolor="black", capsize=3, linewidth=1)
                vals = [r[metric] for r in rows if r["experiment"] == label]
                offsets = [0] if len(vals) == 1 else [0.035 * (k - (len(vals)-1)/2) for k in range(len(vals))]
                ax.scatter([pos+d for d in offsets], vals,
                           color=bars[j].get_facecolor(), edgecolors="black", s=18, zorder=3)
        ax.set_xticks(range(len(metrics)), [LABELS[m] for m in metrics])
        ax.legend()
        save(fig, ax, title, filename, "Accuracy (%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-dir", required=True, type=Path,
                        help="Path to storage/nanochat_comparison")
    parser.add_argument("--no-plots", action="store_true", help="Only produce CSV tables")
    args = parser.parse_args()
    root = args.comparison_dir.expanduser().resolve()
    rows = read_results(root / "raw")
    groups = aggregate(rows)
    print_results(rows, groups)
    processed = root / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    write_csv(processed / "experiment_summary.csv", rows)
    write_csv(processed / "experiment_group_summary.csv", groups)
    if not args.no_plots:
        figures = root / "figures" / "evaluation_analysis"
        figures.mkdir(parents=True, exist_ok=True)
        make_figures(rows, groups, figures)
        print(f"Figures: {figures}")
    print(f"CSV tables: {processed}")


if __name__ == "__main__":
    main()