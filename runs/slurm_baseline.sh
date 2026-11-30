#!/bin/bash
#SBATCH --job-name=d12_shared
#SBATCH --partition=h100          # check with sinfo
#SBATCH --account=cs-433  # same as the smoke test
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.log

export PATH=$HOME/.local/bin:$PATH
cd ~/CS-433_LLM-from-scratch
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat_d12
TAG=d12_shared SFT_TAG=e0_baseline bash runs/baseline.sh