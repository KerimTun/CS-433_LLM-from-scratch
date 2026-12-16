#!/bin/bash
# =============================================================================
# Phase 2: RL on an SFT model (fixed pipeline), then the official evaluation.
#   sbatch runs/slurm_rl_phase2.sh <sft_tag> <rl_tag> [math_tokens] [code_tokens]
# Final recipe: 2.5e6 + 2.5e6 tokens ("short RL"). Results: /scratch/$USER/results_p2/<rl_tag>/
# Default 1e7 + 1e7 tokens (~2.1e16 FLOPs, 0.7% of B; ~2 h on an L40S). Saves a checkpoint every
# 100 steps (the RL problems must be built once: python -m scripts.prepare_data --rl).
# =============================================================================
#SBATCH --job-name=rl_p2
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.log
set -e
SFT=${1:?usage: sbatch runs/slurm_rl_phase2.sh <sft_tag> <rl_tag> [math_tokens] [code_tokens]}
TAG=${2:?missing <rl_tag>}
MATH=${3:-1e7}
CODE=${4:-1e7}
export PATH=$HOME/.local/bin:$PATH
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat_p2
export PYTHONUNBUFFERED=1
cd ~/CS-433_LLM-from-scratch
source .venv/bin/activate
echo "Job $SLURM_JOB_ID on $(hostname) | commit $(git log -1 --oneline) | $(date)"
echo "sft=$SFT rl_tag=$TAG math_tokens=$MATH code_tokens=$CODE"
python -m scripts.chat_rl --source sft --model-tag "$SFT" --output-tag "$TAG" \
    --math-tokens "$MATH" --code-tokens "$CODE"
R=${RESULTS_ROOT:-/scratch/$USER/results_p2}/$TAG   # /work is over quota for outputs.jsonl
mkdir -p "$R"
python -m scripts.evaluate --model "rl:$TAG" --output "$R/result.json" --save-outputs "$R/outputs.jsonl"
echo "Done $(date)"
