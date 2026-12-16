#!/bin/bash
# Phase 2: per-domain bits-per-byte of the base models on the same held-out text (~5 min).
#   sbatch runs/slurm_bpb_phase2.sh            (default: the three base models below)
#   sbatch runs/slurm_bpb_phase2.sh base:d12_p2_mix:2000 base:d12_p2_mix:4000 base:d12_p2_mix:7000
#SBATCH --job-name=bpb_p2
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.log
set -e
export PATH=$HOME/.local/bin:$PATH
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat_p2
export PYTHONUNBUFFERED=1
cd ~/CS-433_LLM-from-scratch
source .venv/bin/activate
MODELS=${@:-base:d12_shared base:d12_p2_web base:d12_p2_mix}
python -m analysis.pretrain.domain_bpb --models $MODELS --out results/analysis_p2/domain_bpb_$SLURM_JOB_ID.csv
