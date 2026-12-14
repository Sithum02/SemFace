#!/usr/bin/env bash
# Server side of "learn your real mouth" (train/personal/real_face.py): track -> map -> base -> train -> check.
#   bash tools/personal_real_run.sh VIDEO OUT NAME [GPU] [extra args for `real_face all`]
# Runs on one GPU (default 1 = the Quadro RTX 5000 of the shared server; check nvidia-smi first), at nice 10,
# logging to OUT/run.log. With KEEP_VIDEO=0 (the default for a person's own recording) the video is deleted when
# the run ends; the crops stay in OUT until tools/personal_real_fetch.sh has copied the results back and removed OUT.
set -u
VIDEO=${1:?video}; OUT=${2:?out dir}; NAME=${3:?name}; GPU=${4:-1}
shift $(( $# < 4 ? $# : 4 ))
cd "$(dirname "$0")/.."
source ./env-train.sh >/dev/null 2>&1
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1
[ -f "$HOME/semface_data/insightface/models/buffalo_l/w600k_r50.onnx" ] && export INSIGHTFACE_HOME=$HOME/semface_data/insightface
mkdir -p "$OUT"
echo "$(date '+%F %T') start: $VIDEO -> $OUT (GPU $GPU)" | tee -a "$OUT/run.log"
nice -n 10 python -u -m train.personal.real_face all --video "$VIDEO" --out "$OUT" --name "$NAME" "$@" 2>&1 \
  | grep --line-buffered -v -E "^W0000|^I0000|absl::|XNNPACK|inference_feedback|TensorFlow Lite|x = x\[pos_axes|tform.estimate|TqdmExperimental|for mini_batch in" \
  | tee -a "$OUT/run.log"
rc=${PIPESTATUS[0]}
if [ "${KEEP_VIDEO:-0}" != "1" ]; then rm -f "$VIDEO"; echo "video deleted" | tee -a "$OUT/run.log"; fi
echo "$(date '+%F %T') end rc=$rc" | tee -a "$OUT/run.log"
exit $rc
