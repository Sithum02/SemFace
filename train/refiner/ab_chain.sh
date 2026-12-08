#!/usr/bin/env bash
# A refiner A/B on the GPU server: train another student preset on exactly v3's
# data (the HDTF train identities + 32 public avatars; train/refiner/README.md
# "v3") from scratch, then evaluate it like v3. Run it in tmux after v3_chain.sh:
#   PRESET=base5 GPU=1 bash train/refiner/ab_chain.sh 2>&1 | tee -a ~/semface_data/ab_base5.log
# Re-running resumes. If the step OOMs (v3 itself peaked at 23.0 of 24 GB with a
# 256-sample buffer on the GPU), it resumes once with a 192-sample buffer.
set -uo pipefail
source ~/semface/env-train.sh
PRESET=${PRESET:?set PRESET, e.g. base5}
GPU=${GPU:-1}
STEPS=${STEPS:-200000}
NAME=${NAME:-v3_$PRESET}
T=~/semface_data/refiner_tracked
PAIRS=outputs/refiner/server_seed/flame_codes.npz
RUN=outputs/refiner/$NAME
OUT=weights/refiner/student_$NAME.pt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "$(date '+%m-%d %H:%M:%S') [$NAME] $*"; }
quiet() { grep --line-buffered -v -E '^(W0000|I0000)|XNNPACK|absl::|avatar [0-9]+:'; }
evaluate() {   # name, student, tracked dir, samples per reference
  CUDA_VISIBLE_DEVICES=$GPU python -W ignore -m train.refiner.evaluate --student "$2" --refs \
      --refs-from-tracked "$3" --pairs "$PAIRS" --n "$4" --seed 123 --out "outputs/refiner/eval_$1" 2>&1 \
      | grep -E '^(liveportrait|fomm|hdtf)|overall'
}
train() {      # replay buffer size
  CUDA_VISIBLE_DEVICES=$GPU python -W ignore -u -m train.refiner.train --refs --preset "$PRESET" \
      --refs-from-tracked "$T/train" --holdout-from-tracked "$T/holdout" \
      --pairs "$PAIRS" --codes "outputs/codes_public/*.npz" \
      --steps "$STEPS" --batch 8 --buffer "$1" --buffer-device cuda --fresh 4 --teacher-chunk 4 --gs-device cpu \
      --perceptual lpips-alex --log-every 100 --ckpt-every 1000 --sample-every 2000 --export-minutes 30 \
      --val 8 --val-holdout 8 --run-dir "$RUN" --out "$OUT" --onnx --resume \
      2>&1 | quiet >> "outputs/refiner/$NAME.log"
  return "${PIPESTATUS[0]}"
}

[ "$(ls "$T/train" | wc -l)" -ge 100 ] || { log "only $(ls "$T/train" | wc -l) avatars in $T/train; run v3_chain.sh first"; exit 1; }
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
  [ "$free" -ge 22000 ] && break
  log "GPU $GPU has only ${free} MiB free; waiting for 22 GB"
  sleep 600
done
log "training $PRESET from scratch on GPU $GPU to step $STEPS (log: outputs/refiner/$NAME.log)"
train 256; rc=$?
if [ "$rc" -ne 0 ] && grep -q "out of memory" "outputs/refiner/$NAME.log"; then
  log "out of memory with a 256-sample buffer; resuming with 192"
  train 192; rc=$?
fi
log "training exited with code $rc"
[ "$rc" -eq 0 ] || exit "$rc"

# v3's server numbers: unseen 26.82 dB, seen 29.89 dB, all 19 held-out people 29.61 dB
log "$NAME on the 4 public hold-outs (unseen):"
evaluate "${NAME}_server_unseen" "$OUT" outputs/refiner/tracked_public_holdout 16
log "$NAME on s7 and s42 (seen):"
evaluate "${NAME}_server_seen" "$OUT" outputs/refiner/tracked_public_seen 16
log "$NAME on every held-out person (HDTF val + public):"
evaluate "${NAME}_server_heldout" "$OUT" "$T/holdout" 4
log "done"
