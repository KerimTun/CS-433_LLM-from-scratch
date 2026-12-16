#!/bin/bash
#SBATCH --job-name=eval
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --partition=l40s
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
set -e
cd ~/CS-433_LLM-from-scratch
source .venv/bin/activate
export NANOCHAT_BASE_DIR=/work/cs-433/team_mlck/nanochat
R=/work/cs-433/team_mlck/results/official
mkdir -p $R
for M in "$@"; do
  python -m scripts.evaluate --model sft:$M --output $R/$M.json --save-outputs $R/${M}_outputs.jsonl
done
