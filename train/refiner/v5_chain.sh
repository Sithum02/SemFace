#!/usr/bin/env bash
# Refiner v5 on the GPU server: base5 + identity loss, trained on HDTF + thousands of FFHQ
# faces (a rotating avatar bank) with map v2's code pool. See train/refiner/README.md "v5".
#
# It runs from its own code tree, ~/semface_v5 (the new renderer, bank and map), so the v4
# A/B in ~/semface keeps the old code and map until it ends. The tree is a copy of the code
# with links to ~/semface's third_party, checkpoints, outputs and weights/{mediapipe,refiner};
# weights/arkit_to_flame is its own (map v2).
# It starts from a snapshot of base5's checkpoint (base5 already led v3 by 1.5 dB on unseen
# faces at step 100k), as soon as the first FFHQ faces are exported. FFHQ faces exported
# later join the bank while it trains (--rescan-every; ~/semface_data/ffhq_export_loop.sh).
# At the end it evaluates v5 and every earlier student on the same sets, FFHQ val included.
#   tmux new -s sfv5 'bash ~/semface_v5/train/refiner/v5_chain.sh 2>&1 | tee -a ~/semface_data/v5_chain.log'
# Options: PRESET, INIT, W_ID=0 (if the identity loss loses its A/B; with a new NAME, since
# --resume would continue the old run), GPU=N (skip the auto pick), STEPS, BANK, MIN_FFHQ,
# LR, WARMUP. INIT=none trains from scratch (then use the trainer's LR=5e-4 WARMUP=1000), e.g.
# the wide5 quality tier: NAME=v5w PRESET=wide5 INIT=none LR=5e-4 WARMUP=1000 MIN_FREE=10000.
# Never edit this file on the server while a chain runs it (bash reads it as it goes): deploy a
# changed copy under another name.
set -uo pipefail
source ~/semface/env-train.sh
cd ~/semface_v5 || exit 1
PRESET=${PRESET:-base5}
INIT=${INIT:-outputs/refiner/v5_init_base5.pt}
W_ID=${W_ID:-0.1}
STEPS=${STEPS:-200000}
BANK=${BANK:-512}
ROTATE_N=${ROTATE_N:-16}
CHUNK=${CHUNK:-2}
MIN_FREE=${MIN_FREE:-8000}
MIN_FFHQ=${MIN_FFHQ:-1000}
GPU=${GPU:-auto}
NAME=${NAME:-v5}
LR=${LR:-1e-4}
WARMUP=${WARMUP:-500}
WAIT_FOR=${WAIT_FOR:-}   # start when no process matches this (pgrep -f). Anchor it, e.g.
                         # '^bash train/refiner/ab_chain\.sh': unanchored, it also matches the
                         # tmux command line that set WAIT_FOR, and the chain waits forever
D=~/semface_data
T=$D/refiner_tracked
PAIRS=outputs/refiner/server_seed/flame_codes_v2.npz
export INSIGHTFACE_HOME=$D/insightface
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "$(date '+%m-%d %H:%M:%S') [$NAME] $*"; }
quiet() { grep --line-buffered -v -E '^(W0000|I0000)|XNNPACK|absl::|avatar [0-9]+:'; }
evaluate() {   # name, student, tracked dir, samples per reference
  CUDA_VISIBLE_DEVICES=$GPU python -W ignore -m train.refiner.evaluate --student "$2" --identity --refs \
      --refs-from-tracked "$3" --pairs "$PAIRS" --n "$4" --seed 123 --out "outputs/refiner/eval_$1" 2>&1 \
      | grep -E '^(liveportrait|fomm|hdtf|ffhq)|overall|identity'
}
train() {
  CUDA_VISIBLE_DEVICES=$GPU python -W ignore -u -m train.refiner.train --refs --preset "$PRESET" \
      --refs-from-tracked "$T/train" "$T/ffhq_train" --holdout-from-tracked "$T/holdout" \
      --bank-size "$BANK" --rotate-every 200 --rotate-n "$ROTATE_N" --rescan-every 1000 \
      --pairs "$PAIRS" --codes "outputs/codes_public/*.npz" "${INIT_ARGS[@]}" --lr "$LR" --warmup "$WARMUP"\
      --steps "$STEPS" --batch 8 --buffer 256 --buffer-device cpu --fresh 4 --teacher-chunk "$CHUNK" --gs-device cpu \
      --perceptual lpips-alex --w-id "$W_ID" --log-every 100 --ckpt-every 1000 --sample-every 2000 --export-minutes 30 \
      --val 8 --val-holdout 8 --run-dir "outputs/refiner/$NAME" --out "weights/refiner/student_$NAME.pt" --onnx --resume \
      2>&1 | quiet >> "outputs/refiner/$NAME.log"
  return "${PIPESTATUS[0]}"
}

while [ -n "$WAIT_FOR" ] && pgrep -f "$WAIT_FOR" >/dev/null; do
  log "waiting for $WAIT_FOR to end"
  sleep 600
done
INIT_ARGS=()
if [ "$INIT" != none ]; then
  [ -f "$INIT" ] || { log "no checkpoint at $INIT"; exit 1; }
  INIT_ARGS=(--init "$INIT")
fi
[ -f "$PAIRS" ] || { log "no code pool at $PAIRS"; exit 1; }
[ -f "$INSIGHTFACE_HOME/models/buffalo_l/w600k_r50.onnx" ] || { log "no ArcFace model in $INSIGHTFACE_HOME"; exit 1; }
while [ "$(ls "$T/ffhq_train" 2>/dev/null | grep -c '\.pt$')" -lt "$MIN_FFHQ" ]; do
  log "waiting for $MIN_FFHQ exported FFHQ faces in $T/ffhq_train"
  sleep 120
done
log "$(ls "$T/ffhq_train" | grep -c '\.pt$') FFHQ + $(ls "$T/train" | wc -l) HDTF/public train avatars so far"

if [ "$GPU" = auto ]; then
  while true; do
    read -r GPU free < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
                         | tr -d ',' | sort -k2 -n -r | head -n 1)
    [ "$free" -ge "$MIN_FREE" ] && break
    log "most free GPU is $GPU with ${free} MiB; waiting for $MIN_FREE MiB"
    sleep 300
  done
fi
log "GPU $GPU ($(nvidia-smi --query-gpu=memory.free --format=csv,noheader -i "$GPU") free)"

log "training $NAME ($PRESET from $INIT, lr $LR, identity weight $W_ID, bank $BANK rotating $ROTATE_N/200 steps) to step $STEPS"
train; rc=$?
if [ "$rc" -ne 0 ] && grep -q "out of memory" "outputs/refiner/$NAME.log"; then
  CHUNK=1
  log "out of memory; resuming with teacher chunk 1"
  train; rc=$?
fi
log "$NAME exited with code $rc"
[ "$rc" -eq 0 ] || exit "$rc"

for m in "$NAME" v3 v3_base5 v4_id v4_ctrl; do
  w=weights/refiner/student_$m.pt
  [ -f "$w" ] || continue
  [ -f "outputs/refiner/eval_${m}_ffhq_val.json" ] || { log "$m on the FFHQ val faces:"; evaluate "${m}_ffhq_val" "$w" "$T/ffhq_val" 4; }
done
w=weights/refiner/student_$NAME.pt
log "$NAME on the 4 public hold-outs (unseen):"
evaluate "${NAME}_id_unseen" "$w" outputs/refiner/tracked_public_holdout 16
log "$NAME on s7 and s42 (seen):"
evaluate "${NAME}_id_seen" "$w" outputs/refiner/tracked_public_seen 16
log "$NAME on every held-out person (HDTF val + public):"
evaluate "${NAME}_id_heldout" "$w" "$T/holdout" 4
log "done"
