#!/bin/bash
# =============================================================================
# Shared pretraining (base:d12_shared) + E0 baseline SFT (sft:e0_baseline) on Kuma.
# Wraps runs/baseline.sh (unchanged) with the SLURM settings that work for the course.
#
#   Submit from the repo root, on the login node:
#       mkdir -p logs && sbatch runs/slurm_baseline.sh
#   Follow:   squeue -u $USER   |   tail -f $(ls -t logs/d12_shared_*.log | head -1)
#
# Kuma notes (checked 30 Nov 2026):
#   - account cs-433, QoS "academic" (default, not needed here)
#   - only the l40s partition: h100 denies the academic QoS
#   - at most 5,900 MB of RAM per CPU core: 8 cores -> --mem=46G
#   - first run on L40S: data build ~1 h, then pretraining (~2.5-3.5 h, estimate), SFT + eval ~10 min
# =============================================================================
#SBATCH --job-name=d12_shared
#SBATCH --partition=l40s
#SBATCH --account=cs-433
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.log

set -e
export PATH=$HOME/.local/bin:$PATH                       # so the job finds uv
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat_d12     # real runs only, never the smoke-test folder
export TAG=d12_shared                                    # base checkpoint: base:d12_shared
export SFT_TAG=e0_baseline                               # SFT checkpoint:  sft:e0_baseline

cd ~/CS-433_LLM-from-scratch
echo "Job $SLURM_JOB_ID on $(hostname) | commit $(git log -1 --oneline)"
echo "NANOCHAT_BASE_DIR=$NANOCHAT_BASE_DIR TAG=$TAG SFT_TAG=$SFT_TAG"

bash runs/baseline.sh