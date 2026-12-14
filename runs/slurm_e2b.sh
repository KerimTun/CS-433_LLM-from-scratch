#!/bin/bash

# =============================================================================
# E2b -- Code-oriented supervised fine-tuning
#
# Start from the team's shared pretrained checkpoint.
# Match E0's training compute using 85 optimization steps.
# Evaluate on the full official validation suite.
#
# Submit from the repository root:
#     mkdir -p logs
#     sbatch runs/slurm_e2b.sh
# =============================================================================

#SBATCH --job-name=e2b_code
#SBATCH --partition=l40s
#SBATCH --account=cs-433
#SBATCH --qos=academic
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=46G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.log

set -euo pipefail

# -----------------------------------------------------------------------------
# 1. Initialize execution environment
# -----------------------------------------------------------------------------

cd "$SLURM_SUBMIT_DIR"

export PATH="$HOME/.local/bin:$PATH"
export OMP_NUM_THREADS=1
export PYTHONUNBUFFERED=1

# Activate the previously prepared Python environment.
echo "Activating Python environment..."

source .venv/bin/activate

# Verify CUDA availability.
python - <<'PY'
import torch

print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)

assert torch.cuda.is_available(), "CUDA is not available"

print("GPU:", torch.cuda.get_device_name(0))
PY

SHARED=/work/cs-433/team_mlck/nanochat
CONFIG="$PWD/configs/experiments/e2b"
TAG="e2b_code_${SLURM_JOB_ID}"

MIXTURE="$(cat "$CONFIG/mixture.txt")"

RESULTS="$PWD/results/e2b/$SLURM_JOB_ID"
mkdir -p "$RESULTS"

echo "Job: $SLURM_JOB_ID"
echo "Node: $(hostname)"
echo "Commit: $(git rev-parse HEAD)"
echo "Mixture: $MIXTURE"

git rev-parse HEAD > "$RESULTS/source_commit.txt"
printf '%s\n' "$MIXTURE" > "$RESULTS/mixture.txt"

# -----------------------------------------------------------------------------
# 2. Create isolated experiment storage
# -----------------------------------------------------------------------------

STORAGE_MODE="${CS433_STORAGE:-scratch}"

case "$STORAGE_MODE" in
    scratch)
        STORAGE_ROOT="/scratch/$USER/nanochat_e2b"
        mkdir -p "$STORAGE_ROOT"
        ;;
    local)
        : "${TMPDIR:?Missing node-local TMPDIR}"
        test -d "$TMPDIR"
        STORAGE_ROOT="$TMPDIR"

        findmnt -T "$STORAGE_ROOT"
        df -h "$STORAGE_ROOT"

        AVAILABLE="$(df -B1 --output=avail "$STORAGE_ROOT" | tail -n 1)"
        test "$AVAILABLE" -ge $((20 * 1024**3))
        ;;
    *)
        echo "Invalid storage mode: $STORAGE_MODE" >&2
        exit 1
        ;;
esac

NANOCHAT_BASE_DIR="$(mktemp -d \
    "$STORAGE_ROOT/run_${SLURM_JOB_ID}.XXXXXX")"

export NANOCHAT_BASE_DIR

printf '%s\n' "$STORAGE_MODE" > "$RESULTS/storage_mode.txt"

echo "$NANOCHAT_BASE_DIR" > "$RESULTS/storage.txt"

mkdir -p "$NANOCHAT_BASE_DIR/data/sft"

BASE="$NANOCHAT_BASE_DIR/base_checkpoints/d12_shared"
mkdir -p "$BASE"

echo "Experiment storage: $NANOCHAT_BASE_DIR"

# -----------------------------------------------------------------------------
# 3. Copy the team's shared artifacts
# -----------------------------------------------------------------------------

echo "Copying tokenizer..."

cp -r "$SHARED/tokenizer" \
    "$NANOCHAT_BASE_DIR/"

echo "Copying pretrained checkpoint and optimizer..."

for FILE in \
    model_002520.pt \
    meta_002520.json \
    optim_002520_rank0.pt
do
    cp "$SHARED/base_checkpoints/d12_shared/$FILE" \
        "$BASE/"
done

echo "Copying prepared SFT datasets..."

for SOURCE in gsm8k mbpp tinygsm smoltalk magicoder
do
    cp -r "$SHARED/data/sft/$SOURCE" \
        "$NANOCHAT_BASE_DIR/data/sft/"
done

# -----------------------------------------------------------------------------
# 4. Verify input integrity
# -----------------------------------------------------------------------------

echo "Verifying datasets and tokenizer..."

(
    cd "$NANOCHAT_BASE_DIR"
    sha256sum -c "$CONFIG/input_sha256.txt"
) | tee "$RESULTS/input_verification.txt"

# Record the exact pretrained checkpoint files used.
(
    cd "$BASE"
    sha256sum \
        model_002520.pt \
        meta_002520.json \
        optim_002520_rank0.pt
) > "$RESULTS/base_sha256.txt"

cp "$BASE/meta_002520.json" \
    "$RESULTS/base_metadata.json"

# Inspect the allocated GPU.
nvidia-smi

# -----------------------------------------------------------------------------
# 5. Train E2b
# -----------------------------------------------------------------------------

echo "Starting E2b supervised fine-tuning..."

python -m scripts.chat_sft \
    --device-type cuda \
    --source base \
    --model-tag d12_shared \
    --model-step 2520 \
    --output-tag "$TAG" \
    --load-optimizer 1 \
    --num-iterations 85 \
    --max-seq-len 1024 \
    --device-batch-size 32 \
    --batch-size 512 \
    --embedding-lr 0.3 \
    --unembedding-lr 0.008 \
    --matrix-lr 0.02 \
    --init-lr-frac 0.8 \
    --warmup-ratio 0.0 \
    --warmdown-ratio 0.5 \
    --final-lr-frac 0.0 \
    --eval-every 200 \
    --eval-tokens 5242880 \
    --val-every 0 \
    --val-max-problems 400 \
    --val-suite data/val \
    --save-every 25 \
    --mixture "$MIXTURE" \
    --run dummy \
    2>&1 | tee "$RESULTS/train.log"

# -----------------------------------------------------------------------------
# 6. Verify training completion and compute
# -----------------------------------------------------------------------------

CHECKPOINT="$NANOCHAT_BASE_DIR/chatsft_checkpoints/$TAG"

test -f "$CHECKPOINT/model_000085.pt"
test -f "$CHECKPOINT/meta_000085.json"

grep -F "Loaded optimizer state from pretrained checkpoint" \
    "$RESULTS/train.log"

cp "$CHECKPOINT/meta_000085.json" \
    "$RESULTS/metadata.json"

python - "$RESULTS/metadata.json" "$MIXTURE" <<'PY'
import json
import math
import sys

with open(sys.argv[1]) as f:
    meta = json.load(f)

mixture = sys.argv[2]

assert meta["step"] == 85
assert meta["max_seq_len"] == 1024
assert meta["batch_size"] == 512
assert meta["device_batch_size"] == 32
assert meta["total_batch_size"] == 524288

ledger = meta["compute_ledger"]
stage = ledger["stages"][-1]

assert stage["stage"] == "sft"
assert stage["step"] == 85
assert stage["tokens"] == 44564480
assert stage["mixture"] == mixture
assert stage["parent"] == "base:d12_shared:2520"

assert math.isclose(
    stage["flops"],
    3.448630413361152e16,
    rel_tol=1e-5,
)

assert math.isclose(
    ledger["train_flops"],
    1.0569037913889178e18,
    rel_tol=1e-5,
)

print("Compute matching verified.")
print(f"SFT FLOPs: {stage['flops']:.6e}")
print(f"Total FLOPs: {ledger['train_flops']:.6e}")
print(f"Budget used: {100 * ledger['train_flops'] / 3e18:.2f}%")
PY

# -----------------------------------------------------------------------------
# 7. Run official full evaluation
# -----------------------------------------------------------------------------

# Preserve the final checkpoint before node-local cleanup.
if [[ "$STORAGE_MODE" == "local" ]]; then
    BACKUP_ROOT="$HOME/cs433_checkpoint_backup"
    BACKUP="$BACKUP_ROOT/$TAG"

    (
        umask 077
        mkdir -p "$BACKUP_ROOT"
        mkdir "$BACKUP"

        (
            cd "$CHECKPOINT"
            sha256sum model_000085.pt meta_000085.json
        ) > "$BACKUP/SHA256SUMS"

        cp "$CHECKPOINT/model_000085.pt" "$BACKUP/"
        cp "$CHECKPOINT/meta_000085.json" "$BACKUP/"

        (
            cd "$BACKUP"
            sha256sum -c SHA256SUMS
        )
    )

    printf '%s\n' "$BACKUP" > "$RESULTS/checkpoint_backup.txt"

    echo "PASS: Final checkpoint preserved at $BACKUP"
fi

echo "Starting official evaluation..."

python -m scripts.evaluate \
    --device-type cuda \
    --model "sft:$TAG:85" \
    --suite data/val \
    --families math,code \
    --max-problems -1 \
    --batch-size 256 \
    --output "$RESULTS/evaluation.json" \
    --save-outputs "$RESULTS/outputs.jsonl" \
    2>&1 | tee "$RESULTS/eval.log"

# -----------------------------------------------------------------------------
# 8. Report completion
# -----------------------------------------------------------------------------

echo "============================================================"
echo "E2b completed successfully."
echo "Model: sft:$TAG:85"
echo "Checkpoint: $CHECKPOINT"
echo "Results: $RESULTS"
echo "============================================================"
