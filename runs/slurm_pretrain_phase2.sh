#!/bin/bash
# =============================================================================
# Phase 2 full-budget pretraining of a d12 on one L40S (~6.5-7 h).
#   C_pretrain = 7000 steps x 524,288 tokens x 7.74e8 FLOPs/token = 2.84e18 (94.7% of B),
#   leaving 1.0e17 for SFT (up to 255 steps) + ~2e16 for RL + ~1% margin.
#
#   Usage (Kuma login node, repo root), one job per mixture:
#       sbatch runs/slurm_pretrain_phase2.sh configs/mixtures/phase2_mix.json d12_p2_mix
#       sbatch runs/slurm_pretrain_phase2.sh configs/mixtures/phase2_web.json d12_p2_web
#   Checkpoints: /scratch/$USER/nanochat_p2/base_checkpoints/<tag>/ (every 1000 steps, so a killed
#   job can continue with:  ... --resume-from-step <last saved step>  via EXTRA_ARGS).
# =============================================================================
#SBATCH --job-name=pretrain_p2
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%j.log

set -e
MIX=${1:?usage: sbatch runs/slurm_pretrain_phase2.sh <mixture.json> <model_tag>}
TAG=${2:?usage: sbatch runs/slurm_pretrain_phase2.sh <mixture.json> <model_tag>}
STEPS=${STEPS:-7000}

export PATH=$HOME/.local/bin:$PATH
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat_p2   # see runs/setup_p2_basedir.sh
export PYTHONUNBUFFERED=1   # write log lines immediately (stdout to a file is otherwise held in large blocks)
cd ~/CS-433_LLM-from-scratch
source .venv/bin/activate
echo "Job $SLURM_JOB_ID on $(hostname) | commit $(git log -1 --oneline) | $(date)"
echo "mixture=$MIX tag=$TAG steps=$STEPS extra=$EXTRA_ARGS"

python -m scripts.base_train --depth 12 --mixture "$MIX" --model-tag "$TAG" \
    --num-iterations "$STEPS" --batch-size 512 --device-batch-size 32 \
    --save-every 1000 --sample-every -1 $EXTRA_ARGS

echo "Done $(date)"
