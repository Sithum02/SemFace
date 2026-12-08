#!/usr/bin/env bash
# Refiner v4 on the GPU server: v3 fine-tuned with the identity loss
# (train/refiner/identity.py; laptop trial 8 Dec: ArcFace similarity to the
# teacher +0.019 over a control at w_id 0.1, -0.09 dB PSNR). Same data and flags
# as v3, plus a control run without the identity term, so the gain is measured
# fairly. Then evaluates v3, base5 (if trained), v4_id and v4_ctrl with --identity.
# Waits for ab_chain.sh (base5) to finish (WAIT_AB=1) and for GPU $GPU to have MIN_FREE MiB. Run in tmux:
#   GPU=1 bash train/refiner/v4_chain.sh 2>&1 | tee -a ~/semface_data/v4_chain.log
# On a 16 GB card (8 Dec: GPU2, the RTX 5000, while another user shared GPU1), keep
# the replay buffer in host RAM and halve the teacher chunk:
#   GPU=2 WAIT_AB=0 BUFDEV=cpu CHUNK=2 MIN_FREE=14000 bash train/refiner/v4_chain.sh ...
# Re-running resumes each run from its own checkpoint.
set -uo pipefail
source ~/semface/env-train.sh
GPU=${GPU:-1}
STEPS=${STEPS:-40000}
W_ID=${W_ID:-0.1}
WAIT_AB=${WAIT_AB:-1}
BUFDEV=${BUFDEV:-cuda}
CHUNK=${CHUNK:-4}
MIN_FREE=${MIN_FREE:-22000}
T=~/semface_data/refiner_tracked
PAIRS=outputs/refiner/server_seed/flame_codes.npz
INIT=outputs/refiner/v3/ckpt_last.pt
export INSIGHTFACE_HOME=~/semface_data/insightface      # buffalo_l/w600k_r50.onnx, for the loss and evaluate --identity
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "$(date '+%m-%d %H:%M:%S') [v4] $*"; }
quiet() { grep --line-buffered -v -E '^(W0000|I0000)|XNNPACK|absl::|avatar [0-9]+:'; }
evaluate() {   # name, student, tracked dir, samples per reference
  CUDA_VISIBLE_DEVICES=$GPU python -W ignore -m train.refiner.evaluate --student "$2" --identity --refs \
      --refs-from-tracked "$3" --pairs "$PAIRS" --n "$4" --seed 123 --out "outputs/refiner/eval_$1" 2>&1 \
      | grep -E '^(liveportrait|fomm|hdtf)|overall|identity'
}
train() {      # run name, identity weight, replay buffer size, teacher chunk
  CUDA_VISIBLE_DEVICES=$GPU python -W ignore -u -m train.refiner.train --refs \
      --refs-from-tracked "$T/train" --holdout-from-tracked "$T/holdout" \
      --pairs "$PAIRS" --codes "outputs/codes_public/*.npz" --init "$INIT" --lr 1e-4 --warmup 500 \
      --steps "$STEPS" --batch 8 --buffer "$3" --buffer-device "$BUFDEV" --fresh 4 --teacher-chunk "$4" --gs-device cpu \
      --perceptual lpips-alex --w-id "$2" --log-every 100 --ckpt-every 1000 --sample-every 2000 --export-minutes 30 \
      --val 8 --val-holdout 8 --run-dir "outputs/refiner/$1" --out "weights/refiner/student_$1.pt" --onnx --resume \
      2>&1 | quiet >> "outputs/refiner/$1.log"
  return "${PIPESTATUS[0]}"
}

[ -f "$INSIGHTFACE_HOME/models/buffalo_l/w600k_r50.onnx" ] || { log "no ArcFace model in $INSIGHTFACE_HOME"; exit 1; }
[ -f "$INIT" ] || { log "no v3 checkpoint at $INIT"; exit 1; }
while [ "$WAIT_AB" = 1 ] && pgrep -f "train/refiner/ab_chain.sh" >/dev/null; do
  log "waiting for ab_chain.sh (base5) to finish"
  sleep 900
done
while true; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
  [ "$free" -ge "$MIN_FREE" ] && break
  log "GPU $GPU has only ${free} MiB free; waiting for $MIN_FREE MiB"
  sleep 600
done

BUF=256
for run in "v4_id:$W_ID" "v4_ctrl:0"; do
  name=${run%%:*}; w=${run#*:}
  log "training $name (identity weight $w, buffer $BUF on $BUFDEV, teacher chunk $CHUNK) on GPU $GPU to step $STEPS"
  train "$name" "$w" "$BUF" "$CHUNK"; rc=$?
  if [ "$rc" -ne 0 ] && grep -q "out of memory" "outputs/refiner/$name.log"; then
    # the control then uses the same, smaller setting
    if [ "$BUFDEV" = cuda ] && [ "$BUF" -eq 256 ]; then BUF=192; else CHUNK=1; fi
    log "out of memory; resuming $name with buffer $BUF, teacher chunk $CHUNK"
    train "$name" "$w" "$BUF" "$CHUNK"; rc=$?
  fi
  log "$name exited with code $rc"
  [ "$rc" -eq 0 ] || exit "$rc"
done

# v3's server numbers (no identity then): unseen 26.82 dB, seen 29.89 dB, all 19 held-out people 29.61 dB
for m in v3 v3_base5 v4_id v4_ctrl; do
  w=weights/refiner/student_$m.pt
  [ -f "$w" ] || continue
  log "$m on the 4 public hold-outs (unseen):"
  evaluate "${m}_id_unseen" "$w" outputs/refiner/tracked_public_holdout 16
  log "$m on s7 and s42 (seen):"
  evaluate "${m}_id_seen" "$w" outputs/refiner/tracked_public_seen 16
  log "$m on every held-out person (HDTF val + public):"
  evaluate "${m}_id_heldout" "$w" "$T/holdout" 4
done
log "done"
