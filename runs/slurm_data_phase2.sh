#!/bin/bash
# =============================================================================
# Phase 2 data build on a CPU node (no GPU needed): downloads, filters, deduplicates,
# decontaminates and tokenizes the NEW sources of configs/data/phase2.json into the
# shared team folder. Sources already built (team.json) are not touched.
#
#   On the Kuma login node, from the repo root (once: bash runs/setup_p2_basedir.sh):
#       mkdir -p logs && sbatch runs/slurm_data_phase2.sh
#   Follow:   squeue -u $USER   |   tail -f $(ls -t logs/data_phase2_*.log | head -1)
#
# Runs on Kuma (a GPU node, GPU unused) because the data must be on Kuma's /scratch, where the
# pretraining reads it: /work is over quota. Kuma allows at most 8 cores per GPU.
# Expected: ~2-3 h, ~80 GB in /scratch/$USER/nanochat_p2 (raw parquet + built sources).
# =============================================================================
#SBATCH --job-name=data_phase2
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.log

set -e
export PATH=$HOME/.local/bin:$PATH
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat_p2
export UV_CACHE_DIR=/scratch/$USER/.uv-cache

cd ~/CS-433_LLM-from-scratch
source .venv/bin/activate
echo "Job $SLURM_JOB_ID on $(hostname) | commit $(git log -1 --oneline) | $(date)"
test -L $NANOCHAT_BASE_DIR/tokenizer || { echo 'Run bash runs/setup_p2_basedir.sh first'; exit 1; }
df -h /scratch | tail -1

python -m scripts.prepare_data --config configs/data/phase2.json \
    --only fineweb10,finemath12,codeparrot10,tinygsm_xl --num-workers 6

echo "Done $(date)"
du -sh $NANOCHAT_BASE_DIR/raw $NANOCHAT_BASE_DIR/data/{fineweb10,finemath12,codeparrot10,tinygsm_xl} 2>/dev/null || true
