#!/bin/bash
# =============================================================================
# Phase 2 data build on a CPU node (no GPU needed): downloads, filters, deduplicates,
# decontaminates and tokenizes the NEW sources of configs/data/phase2.json into the
# shared team folder. Sources already built (team.json) are not touched.
#
#   Submit on the Jed login node (jed.hpc.epfl.ch), from the repo root:
#       mkdir -p logs && sbatch runs/slurm_data_phase2.sh
#   Follow:   squeue -u $USER   |   tail -f $(ls -t logs/data_phase2_*.log | head -1)
#
# If Jed rejects the partition/QoS, the same script works on Kuma with a GPU node
# (that is how the team data was built): add  --partition=l40s --gres=gpu:1  on the sbatch line.
# Expected: ~1-3 h, ~60 GB in /work (raw parquet + tokenized shards).
# =============================================================================
#SBATCH --job-name=data_phase2
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=academic
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=05:00:00
#SBATCH --output=logs/%x_%j.log

set -e
export PATH=$HOME/.local/bin:$PATH
export NANOCHAT_BASE_DIR=/work/cs-433/team_mlck/nanochat
export UV_CACHE_DIR=/scratch/$USER/.uv-cache

cd ~/CS-433_LLM-from-scratch
source .venv/bin/activate
echo "Job $SLURM_JOB_ID on $(hostname) | commit $(git log -1 --oneline) | $(date)"
df -h /work/cs-433 | tail -1

python -m scripts.prepare_data --config configs/data/phase2.json \
    --only fineweb10,finemath12,codeparrot10,tinygsm_xl --num-workers 15

echo "Done $(date)"
du -sh $NANOCHAT_BASE_DIR/data/*/{fineweb10,finemath12,codeparrot10,tinygsm_xl} 2>/dev/null || true
