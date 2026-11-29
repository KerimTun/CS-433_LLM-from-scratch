
#!/usr/bin/env bash

# =============================================================================
# E2 — Exploratory SFT dataset preparation
# =============================================================================
#
# Purpose:
#   Prepare exploratory subsets of the official SFT datasets for qualitative
#   and quantitative analysis in experiment E2.
#
#   This script uses the official Nanochat data preparation pipeline without
#   modifying its implementation.
#
# Workflow:
#   1. Locate the repository root.
#   2. Configure isolated storage for exploratory datasets.
#   3. Activate the existing Python virtual environment.
#   4. Select the requested SFT sources.
#   5. Execute the official data preparation pipeline.
#   6. Display the dataset preparation status.
#
# Usage:
#   bash runs/e2_analysis.sh
#   bash runs/e2_analysis.sh magicoder
#   bash runs/e2_analysis.sh mbpp,tinygsm
#   bash runs/e2_analysis.sh gsm8k,metamathqa,smoltalk
#
# Arguments:
#   $1 : str, optional
#       Dataset source name or comma-separated list of source names.
#       Defaults to "magicoder" if omitted or empty.
#
# Environment variables:
#   NANOCHAT_ANALYSIS_DIR:
#       Optional override of the exploratory storage directory.
#
#   NANOCHAT_BASE_DIR:
#       Base storage directory used internally by Nanochat.
#       Set explicitly by this script to isolate exploratory artifacts
#       from smoke-test and official training artifacts.
#
# Prerequisites:
#   - Bash shell.
#   - Existing project virtual environment (.venv).
#   - Installed project dependencies.
#   - Valid configs/data/kerim_e2_analysis.json configuration.
#   - Internet access if the requested datasets are not already cached.
#   - Sufficient disk space and RAM for data preparation.
#
# Output:
#   Prepared datasets and manifests stored under:
#
#       $NANOCHAT_BASE_DIR/data/sft/<source>/
#           train.jsonl
#           val.jsonl
#           manifest.json
#
# Safety and project compliance:
#   - Uses only the official dataset preparation pipeline.
#   - Does not modify protected project source files.
#   - Does not manually alter training conversations.
#   - Does not train a tokenizer or a model.
#   - Does not perform inference or benchmark evaluation.
#   - Does not consume the model training FLOP budget.
#
# Limitations:
#   - Dataset preparation may require substantial downloads.
#   - max_docs does not necessarily limit the original download size.
#   - Existing prepared sources may be rebuilt if their configuration changes.
#   - Exploratory document limits do not guarantee representative subsets.
#   - The script prepares datasets but does not perform their statistical
#     or qualitative analysis.
#
# =============================================================================


# -----------------------------------------------------------------------------
# Bash execution safety
# -----------------------------------------------------------------------------

# Enable defensive Bash execution options:
#
#   -e         Exit when a command fails, subject to Bash's exceptions.
#   -u         Treat unset variables as errors.
#   -o pipefail
#              Detect failures within pipelines instead of relying only
#              on the exit status of the final command.
#
# These options help prevent execution from silently continuing after
# common errors. They do not guarantee detection of every possible error.

set -euo pipefail


# -------------------
# Repository location
#

# Determine the repository root using the location of this script,
# independently of the directory from which it is executed.
#
# BASH_SOURCE[0] : path of the current Bash script.
# dirname        : parent directory of the script (runs/).
# /..            : parent of runs/, corresponding to the repository root.
# pwd            : absolute path of the resulting working directory.
# $(...)         : command substitution.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Execute subsequent commands from the repository root so that relative
# paths and Python module imports are resolved correctly.
cd "$REPO_ROOT"


# ---------------------------------
# Exploratory storage configuration
#

# Define an isolated base directory for exploratory SFT datasets.
#
# ${VAR:-default} uses the default value when VAR is unset or empty.
#
# If NANOCHAT_ANALYSIS_DIR is defined and non-empty, use its value.
# Otherwise, use the storage directory alongside the repository.
#
# Any previously configured NANOCHAT_BASE_DIR is deliberately replaced,
# preventing accidental reuse of a stale cluster-specific /scratch path.
#
# The export instruction makes the variable available to child processes,
# including the official Nanochat data preparation script.

export NANOCHAT_BASE_DIR="${NANOCHAT_ANALYSIS_DIR:-$REPO_ROOT/../storage/nanochat_e2_analysis}"

# Create the storage directory and any missing parent directories.
# The -p option prevents errors if the directory already exists.
mkdir -p "$NANOCHAT_BASE_DIR"

# Convert the storage location into a canonical absolute path.
export NANOCHAT_BASE_DIR="$(realpath "$NANOCHAT_BASE_DIR")"


# ------------------
# Python environment
# 

# Activate the existing project virtual environment.
#
# Unlike smoke_cpu.sh, this script does not install uv, create a new
# virtual environment, or synchronize project dependencies.
#
# The environment is assumed to have been configured previously.

# TODO : maybe change it so that it also configures the environnement ????

source .venv/bin/activate


# ------------------------
# Dataset source selection
# 

# Read the first positional command-line argument.
#
# If no argument is supplied, prepare Magicoder by default.
# Multiple source names can be supplied as a comma-separated string.
#
# Examples:
#   magicoder
#   mbpp,tinygsm
#   gsm8k,metamathqa,smoltalk

SOURCES="${1:-magicoder}"

# Display the active storage location and selected sources.
# This helps identify configuration mistakes before data preparation.
echo "Storage: $NANOCHAT_BASE_DIR"
echo "Preparing: $SOURCES"


# ----------------------------------
# Official data preparation pipeline
#

# Execute the official Nanochat data preparation module.
#
# --config:
#   Specifies the JSON configuration containing the dataset recipes.
#
# --only:
#   Restricts preparation to the requested source names.
#
# --num-workers:
#   Configures parallel workers used by the preparation pipeline.
#   Four workers are selected for local exploratory processing.
#
# The official pipeline handles:
#   - Dataset loading and downloading.
#   - Conversation formatting.
#   - Document selection.
#   - Deduplication.
#   - Decontamination.
#   - Training/validation splitting.
#   - Manifest and fingerprint generation.
#
# Prepared artifacts are written to NANOCHAT_BASE_DIR.
# The official pipeline, rather than this script, determines whether
# an existing prepared source needs to be rebuilt.

python -m scripts.prepare_data \
    --config configs/data/kerim_e2_analysis.json \
    --only "$SOURCES" \
    --num-workers 4


# --------------------------
# Dataset preparation status
# 

# Display the official dataset catalog and indicate which sources
# have been built in the currently configured storage directory.
#
# This is a preparation-status check, not an independent verification
# of dataset contents, fingerprints, or statistical representativeness.

python -m scripts.prepare_data --list


# ------------------
# Completion message
# 

# Display the location of the prepared SFT datasets.
# This directory is subsequently accessed by inspect_datasets.py
# and dataset_stats.py.

echo ""
echo "Prepared datasets:"
echo "$NANOCHAT_BASE_DIR/data/sft/"





#   TODO : REMOVE -- OLD
#
#
# 
# #!/usr/bin/env bash
# 
# # E2 exploratory SFT dataset preparation.
# # No tokenizer or model training.
# 
# set -euo pipefail    # NOTE to self : this instruction enables three Bash safety options -- it makes this script more reliable by preventing it from silently continuing when something goes wrong.
# 
# # Locate the repository, independently of
# # the current working directory.
# REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# cd "$REPO_ROOT"
# 
# # Keep exploratory artifacts isolated.
# export NANOCHAT_BASE_DIR="${NANOCHAT_ANALYSIS_DIR:-$REPO_ROOT/../storage/nanochat_e2_analysis}"
# 
# mkdir -p "$NANOCHAT_BASE_DIR"
# export NANOCHAT_BASE_DIR="$(realpath "$NANOCHAT_BASE_DIR")"
# 
# # Activate the existing project environment.
# source .venv/bin/activate
# 
# # Select the dataset(s) to prepare.
# SOURCES="${1:-magicoder}"
# 
# echo "Storage: $NANOCHAT_BASE_DIR"
# echo "Preparing: $SOURCES"
# 
# # Use the official data preparation pipeline.
# python -m scripts.prepare_data \
#     --config configs/data/kerim_e2_analysis.json \
#     --only "$SOURCES" \
#     --num-workers 4
# 
# # Dataset preparation status
# # Verify preparation status.
# python -m scripts.prepare_data --list
# 
# # Completion message
# #
# #   Displays the location of the prepared SFT datasets.
# #   This directory is subsequently accessed by inspect_datasets.py
# #   and dataset_stats.py.
# echo ""
# echo "Prepared datasets:"
# echo "$NANOCHAT_BASE_DIR/data/sft/"
