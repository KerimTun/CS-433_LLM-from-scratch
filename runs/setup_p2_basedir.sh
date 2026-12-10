#!/bin/bash
# =============================================================================
# Phase 2 base folder on Kuma's /scratch (the team folder in /work hit its quota:
# "[Errno 122] Disk quota exceeded"). Run ONCE on the Kuma login node:
#       bash runs/setup_p2_basedir.sh
#
# Result: /scratch/$USER/nanochat_p2 looks like the team folder, but
#   - everything that already exists in /work (tokenizer, built data sources, checkpoints, ...)
#     is a symlink to /work: nothing is copied, nothing in /work is modified;
#   - everything NEW (raw downloads, new data sources, Phase 2 checkpoints) is written to /scratch.
# Run it again later to pick up new things teammates put in /work (existing links are kept).
# /scratch is purged after 30 days: copy the FINAL chosen checkpoint to /work before Dec 17.
# =============================================================================
set -e
SRC=/work/cs-433/team_mlck/nanochat
DST=/scratch/$USER/nanochat_p2
mkdir -p "$DST/raw"
chmod 755 /scratch/$USER "$DST"   # teammates can read Phase 2 data and checkpoints

for entry in "$SRC"/*; do
    name=$(basename "$entry")
    if [ -d "$entry" ] && [ "$name" != "raw" ] && [ "$name" != "tokenizer" ] && [ "$name" != "task_data" ]; then
        # a folder whose CONTENTS grow (data/, base_checkpoints/, ...): real folder here, one link per item
        mkdir -p "$DST/$name"
        for item in "$entry"/*; do
            [ -e "$item" ] || continue
            [ -e "$DST/$name/$(basename "$item")" ] || ln -s "$item" "$DST/$name/$(basename "$item")"
        done
    elif [ "$name" != "raw" ]; then
        [ -e "$DST/$name" ] || ln -s "$entry" "$DST/$name"   # tokenizer, task_data, files: link as a whole
    fi
done
chmod -R a+rX "$DST" 2>/dev/null || true

echo "Phase 2 base folder: $DST"
ls -l "$DST" "$DST/data" | head -40
df -h /scratch | tail -1
