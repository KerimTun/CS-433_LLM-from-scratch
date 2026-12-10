#!/usr/bin/env bash
# Optional team analysis infrastructure; never changes Nanochat's storage resolver.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    printf 'Usage: bash runs/init_storage.sh [STORAGE_ROOT]\nDefault: sibling storage/ directory (or PROJECT_STORAGE_ROOT).\nCreates directories and a README only; no downloads or training.\n'
    exit 0
fi
if (( $# > 1 )); then echo 'Expected at most one storage path.' >&2; exit 2; fi
ROOT="$(realpath -m -- "${1:-${PROJECT_STORAGE_ROOT:-$REPO_ROOT/../storage}}")"
case "$ROOT/" in
    /|//|"$REPO_ROOT/"*) echo 'Choose a storage root outside the repository, not /.' >&2; exit 2;;
esac
# Refuse an ancestor of the checkout too, to avoid operating in $HOME or /work.
case "$REPO_ROOT/" in "$ROOT/"*) echo 'Choose a dedicated storage root, not an ancestor of the repository.' >&2; exit 2;; esac
DIRS=(nanochat nanochat_smoke
      nanochat_e2_analysis/analysis_results nanochat_e2_analysis/data/sft
      nanochat_e2_quantitative/analysis_results nanochat_e2_quantitative/data/sft
      nanochat_e2_archive
      nanochat_comparison/raw/checkpoint_metadata nanochat_comparison/raw/official
      nanochat_comparison/processed nanochat_comparison/figures/evaluation_analysis
      nanochat_comparison/mixture_analysis/data/sft)
# Preflight every intended directory component. Never traverse internal symlinks.
for rel in "${DIRS[@]}"; do
    path="$ROOT"
    IFS=/ read -r -a parts <<< "$rel"
    for part in "${parts[@]}"; do
        path="$path/$part"
        if [[ -L "$path" || ( -e "$path" && ! -d "$path" ) ]]; then
            printf 'Unsafe destination: %s\n' "$path" >&2; exit 1
        fi
    done
done
for rel in "${DIRS[@]}"; do mkdir -p -- "$ROOT/$rel"; done
# Keep any existing storage README (including detailed personal documentation).
if [[ ! -e "$ROOT/README.md" && ! -L "$ROOT/README.md" ]]; then
    (set -o noclobber; cat "$REPO_ROOT/docs/storage_layout.md" > "$ROOT/README.md")
fi
printf 'Storage layout ready: %s\nNo datasets, tokenizers, checkpoints or results were downloaded or modified.\nSet NANOCHAT_BASE_DIR explicitly for each official command.\n' "$ROOT"
