#!/bin/bash
# =============================================================================
# runs/experiment.sh: rebuilds our submitted model from scratch, end to end, without manual steps.
#
#   NPROC=1 bash runs/experiment.sh          # 1 GPU (what we used: one L40S on Kuma)
#   NPROC=4 bash runs/experiment.sh          # 4 GPUs on one node
#
# Recipe (Phase 2, team_mlck), compute counted with the official ledger (B = 3e18 FLOPs):
#   1. data       configs/data/phase2.json: FineWeb (10 files), FineMath-4+ (12 files), CodeParrot-clean (10 files);
#                 SFT: GSM8K, MBPP, MetaMathQA, TinyGSM (600K problems); the fixed RL problems.
#                 Standard pipeline: deduplication + decontamination against the evaluation suites.
#   2. tokenizer  the fixed course tokenizer (CPU, free).
#   3. pretrain   d12, 7000 steps x 512 sequences x 1024 tokens, mixture configs/mixtures/phase2_mix.json
#                 (55% web, 25% math, 20% code)                                           C_pretrain = 2.840e18
#   4. SFT        255 steps, mixture "gsm8k:12,mbpp:24,tinygsm_xl:0.5,metamathqa:0.9" (E5, 3x longer)
#                                                                                          C_SFT      = 1.035e17
#   5. RL         2.5e6 math tokens + 2.5e6 code tokens (short RL: longer RL collapses the policy)
#                                                                                          C_RL       ~ 5.2e15
#                                                                                          total      ~ 98.3% of B
#   6. evaluation on the validation suite (data/val), 7. packaging with make_submission.
# Validation score of this recipe: 28.98 +/- 0.31 over 3 runs (SFT alone: 27.46 +/- 1.31). Runs differ by a few
# tenths to a point (SFT and RL are not deterministic on GPU).
# Measured on 1x L40S: data ~2-3 h (download), pretraining 6.5 h, SFT 14 min, RL 16 min, evaluation 1 min.
#
# Testing the runner at small scale (all defaults below are the recipe; only change them for a test):
#   SKIP_DATA=1 DEPTH=4 PRETRAIN_STEPS=20 SFT_STEPS=5 RL_TOKENS=2e4 TAG=smoke OUT=submission_smoke bash runs/experiment.sh
# SKIP_DATA=1 (tests only) reuses the data already built in $NANOCHAT_BASE_DIR: prepare_data always downloads the
# raw files first (~80 GB), even for sources that are up to date.
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
NPROC="${NPROC:-1}"                    # number of GPUs
TAG="${TAG:-d12_p2_mix}"               # tag of the base checkpoint; SFT and RL get $TAG-based tags
SFT_TAG="${SFT_TAG:-${TAG}_sft}"
RL_TAG="${RL_TAG:-${TAG}_rl}"
OUT="${OUT:-submission}"
DEPTH="${DEPTH:-12}"
PRETRAIN_STEPS="${PRETRAIN_STEPS:-7000}"
SFT_STEPS="${SFT_STEPS:-255}"
RL_TOKENS="${RL_TOKENS:-2.5e6}"        # per family: math and code
SKIP_DATA="${SKIP_DATA:-}"             # tests only, see above
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi
echo "experiment.sh | commit $(git log -1 --oneline 2>/dev/null) | base dir $NANOCHAT_BASE_DIR | NPROC=$NPROC | $(date)"

# -----------------------------------------------------------------------------
# Step 1: data (only the sources in the lineage of the submitted model; 'fineweb' is the tokenizer's source)
if [ -z "$SKIP_DATA" ]; then
python -m scripts.prepare_data --config configs/data/phase2.json \
    --only fineweb,fineweb10,finemath12,codeparrot10,gsm8k,mbpp,metamathqa,tinygsm_xl
python -m scripts.prepare_data --rl
fi

# Step 2: tokenizer (fixed, trained on the source 'fineweb')
python -m scripts.tok_train

# -----------------------------------------------------------------------------
# Step 3: pretraining
$LAUNCH scripts.base_train $SEP --depth "$DEPTH" --mixture configs/mixtures/phase2_mix.json \
    --num-iterations "$PRETRAIN_STEPS" --batch-size 512 --device-batch-size 32 \
    --save-every 1000 --sample-every -1 --model-tag "$TAG"

# Step 4: SFT (one pass over this mixture is ~255 steps; --num-iterations caps it there)
$LAUNCH scripts.chat_sft $SEP --model-tag "$TAG" --output-tag "$SFT_TAG" \
    --mixture "gsm8k:12,mbpp:24,tinygsm_xl:0.5,metamathqa:0.9" \
    --num-iterations "$SFT_STEPS" --device-batch-size 32 --val-every -1

# Step 5: RL (fixed pipeline)
$LAUNCH scripts.chat_rl $SEP --source sft --model-tag "$SFT_TAG" --output-tag "$RL_TAG" \
    --math-tokens "$RL_TOKENS" --code-tokens "$RL_TOKENS"

# -----------------------------------------------------------------------------
# Step 6: evaluation on the validation suite + budget report
mkdir -p results
$LAUNCH scripts.evaluate $SEP --model "rl:$RL_TAG" --output "results/${RL_TAG}.json"

# Step 7: packaging, with our data card (how_used notes, team name) from configs/data_card.json
python -m scripts.make_submission --model "rl:$RL_TAG" --runner runs/experiment.sh \
    --data-card configs/data_card.json --out "$OUT"
echo "Done $(date)"
