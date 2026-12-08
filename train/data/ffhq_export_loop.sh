#!/usr/bin/env bash
# Export tracked FFHQ faces every 30 min while the FFHQ chains run, so a training run with
# --rescan-every picks them up without waiting for the chain's own export at the end.
# Writes are atomic (export_tracked._save), and so is the manifest the chains rebuild.
#   tmux new -s sfexport 'bash ~/semface_v5/train/data/ffhq_export_loop.sh 2>&1 | tee -a ~/semface_data/ffhq_chain.log'
set -uo pipefail
source ~/semface/env-train.sh
cd ~/semface_v5 || exit 1
P=~/semface_data/ffhq/prep
T=~/semface_data/refiner_tracked
EVERY=${EVERY:-1800}
export_now() {
  for s in train val; do
    nice -n 10 python -W ignore -m train.refiner.export_tracked hdtf --manifest "$P/manifest.jsonl" --split "$s" \
        --out "$T/ffhq_$s" 2>&1 | grep -E '^hdtf' | sed "s/^/$(date '+%m-%d %H:%M:%S') [export] /"
  done
}
while pgrep -f "ffhq_chain.sh|ffhq_more.sh" >/dev/null; do
  sleep "$EVERY"
  export_now
done
export_now
echo "$(date '+%m-%d %H:%M:%S') [export] FFHQ chains finished; final export done"
