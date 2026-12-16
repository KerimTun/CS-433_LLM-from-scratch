#!/bin/bash
# =============================================================================
# Phase 1: one SFT run on the shared base model (base:d12_shared, step 2520), then the official evaluation.
#
#   sbatch runs/slurm_phase1_sft.sh <sft_tag> <mixture>
#
# E1, E1b, E3, E4 and E5 were launched with these commands typed directly in a terminal. This script was written
# afterwards from the settings recorded in their logs (logs/e1_*.log, e1b_*, e3_*, e4_*, e5_*): base d12_shared
# step 2520, the mixture below, 85 steps (one step = 512 x 1024 tokens, inherited from the base), device batch 32.
# E0 is in runs/slurm_baseline.sh and E2/E2b in runs/slurm_e2.sh and runs/slurm_e2b.sh.
#
#   E1=gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.63
#   E1b=gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.5,smoltalk:0.3
#   E3=gsm8k:4,mbpp:8,tinygsm:1,metamathqa:0.45,magicoder:0.4
#   E4=gsm8k:4,mbpp:8,tinygsm_big:0.8
#   E5=gsm8k:4,mbpp:8,tinygsm_big:0.5,metamathqa:0.3
#   for s in "" _run2 _run3; do
#     sbatch runs/slurm_phase1_sft.sh e1_math$s     $E1
#     sbatch runs/slurm_phase1_sft.sh e1b_half$s    $E1b
#     sbatch runs/slurm_phase1_sft.sh e3_mathcode$s $E3
#     sbatch runs/slurm_phase1_sft.sh e4_tinygsm$s  $E4
#     sbatch runs/slurm_phase1_sft.sh e5_hybrid$s   $E5
#   done
#
# Results: results/<sft_tag>.json and results/<sft_tag>_outputs.jsonl (3-run summary: analysis/comparison/).
# Each run costs 85 x 4.06e14 = 3.45e16 FLOPs (1.15% of B); with the base, 35.23% of B.
# =============================================================================
#SBATCH --job-name=sft_p1
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.log

set -e
TAG=${1:?usage: sbatch runs/slurm_phase1_sft.sh <sft_tag> <mixture>}
MIX=${2:?missing <mixture>}

export PATH=$HOME/.local/bin:$PATH
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat_d12   # the folder of runs/slurm_baseline.sh (base:d12_shared)
export PYTHONUNBUFFERED=1
cd ~/CS-433_LLM-from-scratch
source .venv/bin/activate
echo "Job $SLURM_JOB_ID on $(hostname) | commit $(git log -1 --oneline) | $(date)"
echo "sft_tag=$TAG mixture=$MIX"

python -m scripts.chat_sft --model-tag d12_shared --model-step 2520 --output-tag "$TAG" --mixture "$MIX" \
    --num-iterations 85 --device-batch-size 32

mkdir -p results
python -m scripts.evaluate --model "sft:$TAG" --output "results/$TAG.json" --save-outputs "results/${TAG}_outputs.jsonl"
echo "Done $(date)"
