# Reproduce the December 7 comparison

This is a supplementary analysis of ten already recorded runs, not an evaluator, training runner, or exact training-time token trace. The current Python scripts contain a fixed historical run list, mixture recipes, benchmark sizes and/or expected counts. Do not treat them as general arbitrary-run analysis. Keep their strict checks for this snapshot; generalize in a separate reviewed change later.

## Initialize
From repository root, with the official project environment already installed:

```bash
bash runs/init_storage.sh
STORAGE="$(realpath ../storage)"
COMPARISON="$STORAGE/nanochat_comparison"
MIX_COMPARE="$COMPARISON/mixture_analysis"
```
For an override, use the same explicit storage path in all commands. The initializer does not populate evidence or datasets.

## Obtain the historical evidence
Ask the maintainer of the December 7 comparison to provide an agreed team-only snapshot of `raw/`, `processed/mixture_stats.txt` and optionally the derived tables/figures. Preserve the exact relative paths. Do not reconstruct official E0 results from other checkpoints or count them twice. Verify the archive checksum before extracting into a new directory; do not overwrite existing evidence. Set `COMPARISON` to the extracted snapshot root if different from the default. E1/E1b final metadata is still outstanding, not silently invented.

Required input paths include `raw/official/{e0_baseline,e0_rerun,e0_rerun2}.json`, `raw/<run>/train.log` for all ten runs, `raw/{e1_math,e1_math_run2,e1_math_run3,e1b_half,e1b_half_run2,e1b_half_run3}/results.json`, `raw/e2_code/evaluation.json`, `raw/checkpoint_metadata/d12_shared/meta_002520.json`, and available final SFT metadata. The complete raw tree is preferable.

```bash
python analysis/comparison/analyze_experiment_results.py --comparison-dir "$COMPARISON" --no-plots
python analysis/comparison/analyze_training_configurations.py --comparison-dir "$COMPARISON"
python analysis/comparison/analyze_mixture_stats.py --comparison-dir "$COMPARISON"
```
The first two replace their derived CSVs; the third refuses to overwrite unless `--overwrite` is given. Use a new working snapshot or preserve existing report-used outputs. Remove `--no-plots` to generate figures if matplotlib is installed (it is in the existing `dev` dependency group; use the project's appropriate CPU/GPU environment, not system pip). No GPU is needed for these analyses.

## Optional independent reconstruction of mixture statistics
The raw text report is sufficient to regenerate the mixture CSV. Re-tokenization requires six exact prepared SFT sources (gsm8k, mbpp, tinygsm, smoltalk, magicoder, metamathqa) and the team tokenizer in `MIX_COMPARE`. Copy the agreed versions from the team store into this independent root, verifying dataset manifests, content hashes and tokenizer hashes. Never regenerate those versions with the exploratory data config. Historical E1/E1b fingerprints remain pending. Do not copy checkpoints; none are required. Run from repo root:

```bash
(
  set -euo pipefail
  NANOCHAT_BASE_DIR="$MIX_COMPARE" python -u -m scripts.sft_mix_stats \
    --mixture 'gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1' \
    --mixture 'gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.63' \
    --mixture 'gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5,smoltalk:0.3' \
    --mixture 'gsm8k:4,mbpp:8,tinygsm:1,smoltalk:0.5,magicoder:0.67' \
    --max-seq-len 1024 --batch-size 512 --device-batch-size 32 \
    --target-steps 85 --no-cache \
    | tee "$COMPARISON/processed/mixture_stats.txt"
)
```
Run this in a fresh working copy: `tee` overwrites the report; `--no-cache` also writes fresh cache files. Then run the mixture parser. Matching replay totals and natural steps is not proof of historical token exposure or exact supervision. The official evaluator and checkpoint ledger remain authoritative.
