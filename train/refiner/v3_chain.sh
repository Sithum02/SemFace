#!/usr/bin/env bash
# Refiner v3, unattended on the GPU server (train/refiner/README.md, "v3"):
#   1. While train.data.prepare runs: every 10 min, rebuild the manifest from the
#      finished clips (prepare --manifest-only: the same seed, ratios and forced
#      test people as the main run) and track their references on $GPU.
#   2. When prepare ends: the final manifest, then track whatever is left.
#   3. Export the tracked avatars by identity split (one per person), add the
#      public ones, and train v3 from v2's checkpoint.
#   4. Evaluate v3 like v2 (public hold-outs, seen faces) plus v2 and v3 on the
#      HDTF val people.
# Run it in tmux; re-running is safe (tracking, export and training all resume):
#   GPU=1 bash train/refiner/v3_chain.sh 2>&1 | tee -a ~/semface_data/v3_chain.log
set -uo pipefail
source ~/semface/env-train.sh
GPU=${GPU:-1}
STEPS=${STEPS:-200000}
RAW=~/semface_data/hdtf/raw
P=~/semface_data/hdtf/prep
T=~/semface_data/refiner_tracked
SEL=~/semface_data/hdtf/baseline_sel/selection.json
PAIRS=outputs/refiner/server_seed/flame_codes.npz

log() { echo "$(date '+%m-%d %H:%M:%S') [v3] $*"; }
quiet() { grep --line-buffered -v -E '^(W0000|I0000)|XNNPACK|absl::|avatar [0-9]+:'; }

manifest() {
  python -m train.data.prepare --src "$RAW" --out "$P" --manifest-only --force-test "$SEL" 2>&1 | quiet | tail -1
}

track() {   # 0 = done, 2 = the GPU is short of memory (try later), else the tracker's error code
  local free
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
  if [ "$free" -lt 6000 ]; then
    log "GPU $GPU has only ${free} MiB free; tracking waits"
    return 2
  fi
  CUDA_VISIBLE_DEVICES=$GPU python -m train.data.track_refs --manifest "$P/manifest.jsonl" --gpu 0 --batch 16 \
      --preview "$P/track_preview.jpg" 2>&1 | quiet | tail -3
  return "${PIPESTATUS[0]}"
}

evaluate() {   # name, student, tracked dir, samples per reference
  CUDA_VISIBLE_DEVICES=$GPU python -W ignore -m train.refiner.evaluate --student "$2" --refs \
      --refs-from-tracked "$3" --pairs "$PAIRS" --n "$4" --seed 123 --out "outputs/refiner/eval_$1" 2>&1 \
      | grep -E '^(liveportrait|fomm|hdtf)|overall'
}

# 1. track while prepare runs
while pgrep -f "train.data.prepare .*--workers" >/dev/null; do
  n=$(grep -l '"status": "ok"' "$P"/clips/*/meta.json 2>/dev/null | wc -l)
  log "prepare running: $n clips ok so far"
  if [ "$n" -gt 0 ]; then manifest; track; fi
  sleep 600
done

# 2. the rest
log "prepare finished"
manifest
for pass in 1 2; do                       # a second pass catches anything interrupted
  while true; do track; rc=$?; [ "$rc" -eq 2 ] && { sleep 300; continue; }; break; done
  [ "$rc" -eq 0 ] || log "tracking pass $pass exited with code $rc; continuing with what is tracked"
done
python - <<'EOF'
import json, os
from train.data import records as R
p = os.path.expanduser("~/semface_data/hdtf/prep/splits.json")
s = json.load(open(p))
print("splits:", {k: v["identities"] for k, v in s["counts"].items()}, "status:", s["status"])
EOF

# 3. export and train
mkdir -p "$T"
python -m train.refiner.export_tracked hdtf --manifest "$P/manifest.jsonl" --split train --per-identity 1 --out "$T/train"
python -m train.refiner.export_tracked hdtf --manifest "$P/manifest.jsonl" --split val --per-identity 1 --out "$T/holdout"
cp outputs/refiner/tracked_public/*.pt "$T/train/"
cp outputs/refiner/tracked_public_holdout/*.pt "$T/holdout/"
n_train=$(ls "$T/train" | wc -l); n_hold=$(ls "$T/holdout" | wc -l)
log "avatars: $n_train for training, $n_hold held out"
if [ "$n_train" -lt 100 ]; then log "too few training avatars; stopping before training"; exit 1; fi

mkdir -p outputs/refiner/v3
cp -n outputs/refiner/server_seed/ckpt_last.pt outputs/refiner/v3/
while true; do                            # training peaks near 22 GB (buffer on the GPU)
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU")
  [ "$free" -ge 20000 ] && break
  log "GPU $GPU has only ${free} MiB free; training waits for 20 GB"
  sleep 600
done
log "training v3 on GPU $GPU to step $STEPS (log: outputs/refiner/v3.log)"
CUDA_VISIBLE_DEVICES=$GPU python -W ignore -u -m train.refiner.train --refs \
    --refs-from-tracked "$T/train" --holdout-from-tracked "$T/holdout" \
    --pairs "$PAIRS" --codes "outputs/codes_public/*.npz" \
    --steps "$STEPS" --batch 8 --buffer 256 --buffer-device cuda --fresh 4 --teacher-chunk 4 --gs-device cpu \
    --perceptual lpips-alex --log-every 100 --ckpt-every 1000 --sample-every 2000 --export-minutes 30 \
    --val 8 --val-holdout 8 --run-dir outputs/refiner/v3 --out weights/refiner/student_v3.pt --onnx --resume \
    2>&1 | quiet >> outputs/refiner/v3.log
rc=${PIPESTATUS[0]}
log "training exited with code $rc"
[ "$rc" -eq 0 ] || exit "$rc"

# 4. evaluate (v2's server numbers: unseen 26.16 dB, seen 29.74 dB)
log "v3 on the 4 public hold-outs (unseen):"
evaluate v3_server_unseen weights/refiner/student_v3.pt outputs/refiner/tracked_public_holdout 16
log "v3 on s7 and s42 (seen):"
evaluate v3_server_seen weights/refiner/student_v3.pt outputs/refiner/tracked_public_seen 16
log "v2 and v3 on every held-out person (HDTF val + public):"
evaluate v2_server_heldout outputs/refiner/server_seed/ckpt_last.pt "$T/holdout" 4
evaluate v3_server_heldout weights/refiner/student_v3.pt "$T/holdout" 4
log "done"
