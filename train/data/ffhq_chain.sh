#!/usr/bin/env bash
# FFHQ photos -> tracked avatars for refiner training (v5), on the GPU server.
# Download -> filter (train/data/ffhq_refs.py, CPU at nice 10) -> GAGAvatar tracking
# (train/data/track_refs.py) -> export by identity split (train/refiner/export_tracked.py).
# Every step resumes where it stopped. Run in tmux:
#   GPU=0 bash train/data/ffhq_chain.sh 2>&1 | tee -a ~/semface_data/ffhq_chain.log
# More photos later: SHARDS="data/train-000[0-1][0-9]-*" (20 shards, ~26k photos) and run again.
set -uo pipefail
source ~/semface/env-train.sh
GPU=${GPU:-0}
SHARDS=${SHARDS:-"data/train-0000[0-3]-*"}
D=~/semface_data
P=$D/ffhq/prep
log() { echo "$(date '+%m-%d %H:%M:%S') [ffhq] $*"; }
quiet() { grep --line-buffered -v -E '^(W0000|I0000)|XNNPACK|absl::|clearcut|Source Location|^$'; }

log "download $SHARDS"
hf download Ryan-sjtu/ffhq512-caption --repo-type dataset --include "$SHARDS" --local-dir "$D/ffhq512" \
    2>&1 | tail -n 2 || { log "download failed"; exit 1; }
log "filter faces (MediaPipe, nice 10)"
nice -n 10 python -W ignore -m train.data.ffhq_refs --parquet "$D/ffhq512/data/*.parquet" --out "$P" 2>&1 | quiet
[ "${PIPESTATUS[0]}" -eq 0 ] || { log "filter failed"; exit 1; }
log "track on GPU $GPU"
python -W ignore -m train.data.track_refs --manifest "$P/manifest.jsonl" --gpu "$GPU" \
    --preview "$P/track_preview.jpg" 2>&1 | quiet
[ "${PIPESTATUS[0]}" -eq 0 ] || { log "tracking failed"; exit 1; }
for split in train val; do
  log "export $split"
  python -W ignore -m train.refiner.export_tracked hdtf --manifest "$P/manifest.jsonl" --split "$split" \
      --out "$D/refiner_tracked/ffhq_$split" 2>&1 | quiet
done
log "done: $(ls "$D/refiner_tracked/ffhq_train" | wc -l) train, $(ls "$D/refiner_tracked/ffhq_val" | wc -l) val avatars"
