#!/usr/bin/env bash
# Refiner v5 on the GPU server: base5 + identity loss, trained on HDTF + thousands of FFHQ
# faces (a rotating avatar bank) with map v2's code pool. See train/refiner/README.md "v5".
# It waits for ab_chain.sh / v4_chain.sh (their evaluations run on the old code) and the
# FFHQ chains, copies the staged v5 files into the tree (backing up the old ones), picks the
# GPU with the most free memory, scores the current students on FFHQ val faces nobody trained
# on, trains v5, and evaluates it like v4. Run in tmux:
#   bash train/refiner/v5_chain.sh 2>&1 | tee -a ~/semface_data/v5_chain.log
# Options: PRESET=base INIT=outputs/refiner/v4_id/ckpt_last.pt (if base5 lost its A/B),
# W_ID=0 (if the identity loss lost), GPU=N (skip the auto pick), WAIT=0, STEPS, BANK.
# Re-running resumes from the run's own checkpoint.
set -uo pipefail
source ~/semface/env-train.sh
cd ~/semface
PRESET=${PRESET:-base5}
INIT=${INIT:-outputs/refiner/v3_base5/ckpt_last.pt}
W_ID=${W_ID:-0.1}
STEPS=${STEPS:-200000}
BANK=${BANK:-512}
ROTATE_N=${ROTATE_N:-16}
CHUNK=${CHUNK:-2}
MIN_FREE=${MIN_FREE:-8000}
WAIT=${WAIT:-1}
GPU=${GPU:-auto}
NAME=${NAME:-v5}
D=~/semface_data
T=$D/refiner_tracked
STAGE=$D/v5_stage
PAIRS=outputs/refiner/server_seed/flame_codes_v2.npz
export INSIGHTFACE_HOME=$D/insightface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "$(date '+%m-%d %H:%M:%S') [$NAME] $*"; }
quiet() { grep --line-buffered -v -E '^(W0000|I0000)|XNNPACK|absl::|avatar [0-9]+:'; }
evaluate() {   # name, student, tracked dir, samples per reference
  CUDA_VISIBLE_DEVICES=$GPU python -W ignore -m train.refiner.evaluate --student "$2" --identity --refs \
      --refs-from-tracked "$3" --pairs "$PAIRS" --n "$4" --seed 123 --out "outputs/refiner/eval_$1" 2>&1 \
      | grep -E '^(liveportrait|fomm|hdtf)|overall|identity'
}
train() {
  CUDA_VISIBLE_DEVICES=$GPU python -W ignore -u -m train.refiner.train --refs --preset "$PRESET" \
      --refs-from-tracked "$T/train" "$T/ffhq_train" --holdout-from-tracked "$T/holdout" \
      --bank-size "$BANK" --rotate-every 200 --rotate-n "$ROTATE_N" \
      --pairs "$PAIRS" --codes "outputs/codes_public/*.npz" --init "$INIT" --lr 1e-4 --warmup 500 \
      --steps "$STEPS" --batch 8 --buffer 256 --buffer-device cpu --fresh 4 --teacher-chunk "$CHUNK" --gs-device cpu \
      --perceptual lpips-alex --w-id "$W_ID" --log-every 100 --ckpt-every 1000 --sample-every 2000 --export-minutes 30 \
      --val 8 --val-holdout 8 --run-dir "outputs/refiner/$NAME" --out "weights/refiner/student_$NAME.pt" --onnx --resume \
      2>&1 | quiet >> "outputs/refiner/$NAME.log"
  return "${PIPESTATUS[0]}"
}

while [ "$WAIT" = 1 ] && pgrep -f "train/refiner/(ab|v4)_chain.sh|ffhq_chain.sh|ffhq_more.sh" >/dev/null; do
  log "waiting for the base5 / v4 / FFHQ chains to finish"
  sleep 900
done
[ -f "$INIT" ] || { log "no checkpoint at $INIT"; exit 1; }
[ -f "$INSIGHTFACE_HOME/models/buffalo_l/w600k_r50.onnx" ] || { log "no ArcFace model in $INSIGHTFACE_HOME"; exit 1; }
n_ffhq=$(ls "$T/ffhq_train" 2>/dev/null | wc -l)
[ "$n_ffhq" -gt 0 ] || { log "no FFHQ avatars in $T/ffhq_train"; exit 1; }
log "$n_ffhq FFHQ train avatars, $(ls "$T/train" | wc -l) HDTF/public train avatars"

# the staged v5 files (pruned renderer, rotating bank, code pool, map v2); old ones kept
if [ -d "$STAGE" ]; then
  (cd "$STAGE" && find . -type f) | while read -r f; do
    if [ -f "$f" ] && ! cmp -s "$f" "$STAGE/$f"; then
      mkdir -p "$(dirname "$D/v5_prev/$f")" && cp -p "$f" "$D/v5_prev/$f"
    fi
    mkdir -p "$(dirname "$f")" && cp -p "$STAGE/$f" "$f" && log "installed $f"
  done
fi

if [ "$GPU" = auto ]; then
  while true; do
    read -r GPU free < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
                         | tr -d ',' | sort -k2 -n -r | head -n 1)
    [ "$free" -ge "$MIN_FREE" ] && break
    log "most free GPU is $GPU with ${free} MiB; waiting for $MIN_FREE MiB"
    sleep 600
  done
fi
log "GPU $GPU ($(nvidia-smi --query-gpu=memory.free --format=csv,noheader -i "$GPU") free)"

# baselines on FFHQ faces no student has seen (231 people, 4 expressions each)
for m in v3 v3_base5 v4_id v4_ctrl; do
  w=weights/refiner/student_$m.pt
  [ -f "$w" ] && [ ! -f "outputs/refiner/eval_${m}_ffhq_val.json" ] || continue
  log "$m on the FFHQ val faces:"
  evaluate "${m}_ffhq_val" "$w" "$T/ffhq_val" 4
done

log "training $NAME ($PRESET from $INIT, identity weight $W_ID, bank $BANK rotating $ROTATE_N/200 steps) to step $STEPS"
train; rc=$?
if [ "$rc" -ne 0 ] && grep -q "out of memory" "outputs/refiner/$NAME.log"; then
  CHUNK=1
  log "out of memory; resuming with teacher chunk 1"
  train; rc=$?
fi
log "$NAME exited with code $rc"
[ "$rc" -eq 0 ] || exit "$rc"

w=weights/refiner/student_$NAME.pt
log "$NAME on the FFHQ val faces:"
evaluate "${NAME}_ffhq_val" "$w" "$T/ffhq_val" 4
log "$NAME on the 4 public hold-outs (unseen):"
evaluate "${NAME}_id_unseen" "$w" outputs/refiner/tracked_public_holdout 16
log "$NAME on s7 and s42 (seen):"
evaluate "${NAME}_id_seen" "$w" outputs/refiner/tracked_public_seen 16
log "$NAME on every held-out person (HDTF val + public):"
evaluate "${NAME}_id_heldout" "$w" "$T/holdout" 4
log "done"
