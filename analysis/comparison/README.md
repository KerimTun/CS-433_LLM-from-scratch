# Phase 1 — Consolidated experimental comparison

## Scope

Final quantitative comparison, December 14, 2026.

The analysis covers eight SFT configurations, with three
training repetitions per configuration, for 24 completed runs.

Phase 2 experiments are excluded.

The analysis consumes archived official evaluation results,
training logs, checkpoint metadata and mixture simulations.
It does not train models, prepare datasets or execute generated
model responses.

## Experimental results

Mean ± sample standard deviation across three recorded runs.

| Experiment | Code (%) | Math (%) | Final score |
|---|---:|---:|---:|
| E0 | 9.12 ± 1.28 | 3.40 ± 0.75 | 6.26 ± 0.43 |
| E1 | 13.85 ± 0.83 | 7.65 ± 0.99 | 10.75 ± 0.09 |
| E1b | 10.33 ± 1.94 | 8.12 ± 0.39 | 9.22 ± 1.10 |
| E2 | 10.63 ± 0.63 | 1.77 ± 0.34 | 6.20 ± 0.25 |
| E2b | 5.67 ± 0.58 | 2.00 ± 0.20 | 3.83 ± 0.25 |
| E3 | 11.68 ± 1.89 | 5.92 ± 0.89 | 8.80 ± 0.64 |
| E4 | 19.65 ± 0.13 | 6.16 ± 0.21 | 12.91 ± 0.10 |
| E5 | 21.75 ± 0.90 | 5.91 ± 0.48 | 13.83 ± 0.27 |

The generated CSV files are the authoritative numerical source.

## Analysis implementations

| Script | Responsibility |
|---|---|
| analyze_experiment_results.py | Validate official evaluation records and aggregate scores. |
| analyze_training_configurations.py | Audit training configurations, metadata and compute ledgers. |
| analyze_mixture_stats.py | Match trained mixtures to recorded simulations. |
| plot_mixture_comparison.py | Generate mixture and focused performance figures. |

The evaluation script contains the common run registry.
The configuration audit reuses this registry.

The mixture script additionally registers the exact trained
recipes and simulation reports.

## Storage organization

The final Phase 1 quantitative results and the original
evidence required to reproduce them are committed under:

    analysis/comparison/results/

This directory contains:

    raw/
        checkpoint_metadata/
        official/
        <24 experimental run directories>/
        mixture_stats/

    processed/
        experiment_summary.csv
        experiment_group_summary.csv
        configuration_comparison.csv
        compute_comparison.csv
        mixture_comparison.csv
        mixture_stats.txt
        plotting_requirements.txt

    figures/
        evaluation_analysis/
        mixture_analysis/

    ANALYSIS_COMMIT.txt

ANALYSIS_COMMIT.txt identifies the original analysis revision.

The historical processed/mixture_stats.txt file is an
analysis input and must be retained.

The committed evidence includes the required evaluation
records, training logs, checkpoint metadata and recorded
mixture simulations. Eight report-ready PDF figures are
also included.

Model weights, prepared datasets, generated model responses,
redundant PNG figures and virtual environments are excluded.

## Historical archives

Original shared experimental evidence:

    /work/cs-433/team_mlck/results/

Historical December 7 comparison snapshot:

    /work/cs-433/team_mlck/analysis_snapshots/2026-12-07/

The more comprehensive December 14 comparison archive was
distributed directly to team members after publication to
shared storage failed because of the course storage quota.

These historical archives remain useful for additional
investigation, but are not required for the consolidated
quantitative analysis.

## Prepare the comparison workspace

From the repository root:

    export COMPARISON="$PWD/analysis/comparison/results"

No cluster access, private archive, GPU allocation or
additional model training is required.

To regenerate results without modifying the committed files:

    export COMPARISON="$(mktemp -d)"
    cp -a analysis/comparison/results/. "$COMPARISON/"

## Reproduce the numerical analysis

From the repository root, using Python 3.12:

    python -m analysis.comparison.analyze_experiment_results \
        --comparison-dir "$COMPARISON" \
        --no-plots

    python -m analysis.comparison.analyze_training_configurations \
        --comparison-dir "$COMPARISON"

    python -m analysis.comparison.analyze_mixture_stats \
        --comparison-dir "$COMPARISON" \
        --overwrite

Run these in order: the mixture analysis depends on the
configuration audit CSV.

These commands regenerate the five comparison CSVs in
the selected comparison workspace.

On December 16, 2026, all five CSVs were regenerated
using only the curated repository-local evidence and
matched the original verified December 14 archive
byte-for-byte.

## Reproduce the figures

Use a separate Python environment to avoid changing the
official training environment.

    export PLOT_ENV="$HOME/.venvs/cs433-analysis"

If the plotting environment does not exist:

    uv venv --python 3.12 "$PLOT_ENV"

Install the recorded plotting dependencies:

    uv pip install \
        --python "$PLOT_ENV/bin/python" \
        -r "$COMPARISON/processed/plotting_requirements.txt"

Generate figures:

    "$PLOT_ENV/bin/python" \
        -m analysis.comparison.analyze_experiment_results \
        --comparison-dir "$COMPARISON"

    "$PLOT_ENV/bin/python" \
        -m analysis.comparison.plot_mixture_comparison \
        --comparison-dir "$COMPARISON"

All plotting uses the non-interactive Agg backend.

The recorded plotting environment used Python 3.12.14,
Matplotlib 3.11.2 and NumPy 2.5.5.

## Expected outputs

| CSV | Data records |
|---|---:|
| experiment_summary.csv | 24 |
| experiment_group_summary.csv | 8 |
| configuration_comparison.csv | 24 |
| compute_comparison.csv | 24 |
| mixture_comparison.csv | 8 |

Figures, each exported as PNG and PDF:

| Figure | Content |
|---|---|
| 01_final_scores | Overall scores |
| 02_family_scores | Code and mathematics scores |
| 03_subset_scores | Individual benchmark scores |
| 04_token_composition | Full-mixture rendered-token shares |
| 05_supervision_density | Full-mixture supervision density |
| 06_padding_estimates | Simulated packing padding |
| 07_e2_e2b_benchmarks | Focused E2/E2b comparison |
| 08_supervision_vs_performance | Descriptive supervision-performance relationship |

Use PDF figures for the LaTeX report.

Error bars represent sample standard deviations, not
confidence intervals.

## Training and compute audit

All 24 records passed:

- Architecture matching against the parent metadata.
- Recorded pretrained optimizer momentum loading.
- Complete 85-step training logs.
- Parent compute ledger matching.
- Consistency of mixtures within each configuration.
- Compute ledger verification against checkpoint metadata.
- Evaluation budget matching and budget-limit checks.

There are 24 distinct recorded SFT stage UIDs.

Per-run recorded training compute:

- SFT steps: 85.
- Processed token positions: 44,564,480.
- SFT FLOPs: 3.448630413361152e16.
- Cumulative FLOPs: 1.0569037913889178e18.

Phase 1 aggregate recorded training expenditure:

| Component | FLOPs |
|---|---:|
| Shared pretraining | 1.0224174872553062e18 |
| All 24 SFT runs | 8.276712992066765e17 |
| Combined | 1.8500887864619827e18 |

Shared pretraining is counted once.

These totals exclude Phase 2, evaluation overhead, infrastructure
diagnostics and incidental compute from failed launches.

Aggregate exploration expenditure is distinct from the
training lineage budget of a submitted model.

## Learning-rate discrepancy

E0 uses dataset-driven stopping (num_iterations=-1).

The non-baseline runs have recorded multiplier schedules
matching E2 at two-decimal logging precision.

E0 and E2 complete the same 85 optimization steps but
calculate training progress differently.

The E0 multiplier schedule differs during steps 43-84.

The sums of recorded LR multipliers are:

- E0 baseline: 62.63.
- E2 original run: 63.19.
- Relative difference: approximately 0.89%.

Compute matching is preserved, but comparisons against E0
contain a potential optimization-schedule confound.

No changes to the official scheduler were made.

## Scientific findings

- E5 has the highest mean overall and code-family scores.
- E1b has the highest mean mathematics score.
- E2 improves mean code accuracy relative to E0, with a
  substantial mathematics trade-off.
- E2b performs worse than E2 despite its much larger share
  of code-oriented training sources.
- E2b has the lowest full-mixture supervision density and
  highest estimated packing padding among the configurations.

See the experiment-specific documentation:

- [E2](../e2/README.md)
- [E2b](../e2b/README.md)

## Interpretation and limitations

Mixture statistics describe the full constructed datasets.

Packing, natural-step counts and step ratios are simulation
estimates, not measurements of exact historical training
exposure or consumed supervised-token counts.

The analysis does not independently certify historical
dataset provenance, identical software environments,
independent random seeds or course compliance.

Distinct stage UIDs provide evidence of separate recorded
training stages but do not establish statistical independence.

Multiple dataset properties change simultaneously.
The comparisons do not isolate individual causal effects.

Detailed error analysis across all six E2/E2b runs is pending.

## Adding future experiments

The current comparison implementation is specific to the
24-run Phase 1 campaign.

For future experiments, preserve the original archive and
extend the run registry, recipe registry and relevant audit
expectations explicitly.

Do not silently mix experiments with different evaluation
suites, score definitions or training budgets.

Store large model artifacts, prepared datasets and
unnecessary generated outputs outside Git.

Commit analysis code, configurations, reproduction
documentation and the curated evidence required to
reproduce reported quantitative results.

The committed Phase 1 results directory is a deliberate
exception to the general exclusion of generated results.
