#!/bin/bash
# =============================================================================
# Phase 2: SFT on a Phase 2 base model, then the official evaluation (one job = one run).
#
#   sbatch runs/slurm_sft_phase2.sh <base_tag> <sft_tag> <mixture> [num_iterations]
#
# The E5 recipe (Sam, 85 steps = one pass over this mixture), same for both base models:
#   E5=gsm8k:4,mbpp:8,tinygsm_big:0.5,metamathqa:0.3
#   for r in 1 2 3; do
#     sbatch runs/slurm_sft_phase2.sh d12_p2_mix p2_mix_e5_r$r $E5 85
#     sbatch runs/slurm_sft_phase2.sh d12_p2_web p2_web_e5_r$r $E5 85
#   done
# The same SFT on d12_shared is E5 itself (13.83): the reference point.
#
# Results: /scratch/$USER/results_p2/<sft_tag>/{result.json,outputs.jsonl} (set RESULTS_ROOT to change)
# SFT checkpoints: /scratch/$USER/nanochat_p2/chatsft_checkpoints/<sft_tag>/
# =============================================================================
#SBATCH --job-name=sft_p2
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

set -e
BASE=${1:?usage: sbatch runs/slurm_sft_phase2.sh <base_tag> <sft_tag> <mixture> [num_iterations]}
TAG=${2:?missing <sft_tag>}
MIX=${3:?missing <mixture>}
STEPS=${4:--1}

export PATH=$HOME/.local/bin:$PATH
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat_p2   # see runs/setup_p2_basedir.sh
export PYTHONUNBUFFERED=1
cd ~/CS-433_LLM-from-scratch
source .venv/bin/activate
echo "Job $SLURM_JOB_ID on $(hostname) | commit $(git log -1 --oneline) | $(date)"
echo "base=$BASE sft_tag=$TAG mixture=$MIX steps=$STEPS"

python -m scripts.chat_sft --model-tag "$BASE" --output-tag "$TAG" --mixture "$MIX" \
    --num-iterations "$STEPS" --device-batch-size 32 --val-every -1

R=${RESULTS_ROOT:-/scratch/$USER/results_p2}/$TAG   # /work is over quota for outputs.jsonl
mkdir -p "$R"
python -m scripts.evaluate --model "sft:$TAG" --output "$R/result.json" --save-outputs "$R/outputs.jsonl"
echo "Done $(date)"
