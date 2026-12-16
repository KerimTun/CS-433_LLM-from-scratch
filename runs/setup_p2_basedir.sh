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
#
# To also use what a teammate built in THEIR Phase 2 folder (data sources, checkpoints), give it:
#       bash runs/setup_p2_basedir.sh /scratch/<teammate>/nanochat_p2
# Their items are linked too (read-only); what you train still goes to your own folder.
# /scratch is purged after 30 days: copy the FINAL chosen checkpoint to /work before Dec 17.
# =============================================================================
set -e
WORK=/work/cs-433/team_mlck/nanochat
TEAMMATE=${1:-}
DST=/scratch/$USER/nanochat_p2
mkdir -p "$DST/raw"
chmod 755 /scratch/$USER "$DST"   # teammates can read Phase 2 data and checkpoints

link_from() {   # link everything in folder $1 that is not already in $DST
SRC=$1
for entry in "$SRC"/*; do
    name=$(basename "$entry")
    if [ -d "$entry" ] && [ "$name" != "raw" ] && [ "$name" != "tokenizer" ] && [ "$name" != "task_data" ]; then
        # a folder whose CONTENTS grow (data/, base_checkpoints/, ...): real folder here, one link per item
        mkdir -p "$DST/$name"
        for item in "$entry"/*; do
            [ -e "$item" ] || continue
            sub="$name/$(basename "$item")"
            if [ "$sub" = "data/sft" ] || [ "$sub" = "data/rl" ]; then
                # SFT/RL sources live one level deeper (data/sft/<name>): new ones must land in /scratch too
                [ -L "$DST/$sub" ] && rm "$DST/$sub"   # replaces the whole-folder link of an earlier version
                mkdir -p "$DST/$sub"
                for leaf in "$item"/*; do
                    [ -e "$leaf" ] || continue
                    [ -e "$DST/$sub/$(basename "$leaf")" ] || ln -s "$leaf" "$DST/$sub/$(basename "$leaf")"
                done
            else
                [ -e "$DST/$sub" ] || ln -s "$item" "$DST/$sub"
            fi
        done
    elif [ "$name" != "raw" ]; then
        [ -e "$DST/$name" ] || ln -s "$entry" "$DST/$name"   # tokenizer, task_data, files: link as a whole
    fi
done
}
link_from "$WORK"
if [ -n "$TEAMMATE" ]; then
    [ -d "$TEAMMATE" ] || { echo "Not found: $TEAMMATE"; exit 1; }
    link_from "$TEAMMATE"
fi
chmod -R a+rX "$DST" 2>/dev/null || true

echo "Phase 2 base folder: $DST"
ls -l "$DST" "$DST/data" "$DST/data/sft" "$DST/base_checkpoints" | head -60
df -h /scratch | tail -1
