#!/bin/bash
# The translation relay for a call, on the GPU server: pauses our own GPU jobs while it runs (beside one, the
# voice comes 4-5 s later), and resumes them after.
#   bash ~/semface/tools/relay_call.sh start     # ~1 min; ready when it says so
#   bash ~/semface/tools/relay_call.sh status
#   bash ~/semface/tools/relay_call.sh stop      # always, after the call
# The voice goes on the GPU that is least busy then (teammates use them too), and listening, translation and lips on
# the next; if teammates keep that one busy, listening shares the first (11 Dec, GPU0 at 95 %: phrases heard after
# 6.5 s instead of 7.5 s). If there is no room beside the paused training, the training is ended: the call comes first. Port 8770 (PORT=... to change). More relay options go after "start". If the laptop's connection drops, the
# relay keeps running, and "stop" still works later.
set -u
PORT=${PORT:-8770}
LOG=~/semface/outputs/relay_call
PAUSED=$LOG/paused.txt
JOBS=${JOBS:-'train\.refiner\.(train|personalize|evaluate)|paper_rd|server_rd|train\.audio\.(mt_finetune|mt_clause_kd|mt_distill|mouth_train|asr_stream_eval|asr_kd)'}  # JOBS=none: pause nothing
mkdir -p "$LOG"

ours() {   # our training processes that use a GPU
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | while read -r pid; do
    ps -o user=,args= -p "$pid" 2>/dev/null | grep -qE "^$USER .*($JOBS)" && echo "$pid"
  done | sort -u
}

pick() {   # prints the GPUs for the voice, for translation and lips, and for listening; nothing if they do not fit
  for i in 1 2 3; do
    nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits; sleep 2
  done | python3 -c '
import itertools, sys
util, free = {}, {}
for line in sys.stdin:
    g, u, f = (int(x) for x in line.split(","))
    util[g], free[g] = util.get(g, 0) + u / 3, f
print("GPU use by others:", "  ".join(f"{g}: {u:.0f} %" for g, u in util.items()), file=sys.stderr)
NEED = VOICE, MT, ASR = 8800, 4600, 4000                     # MiB, measured 11 Dec (the voice: 8600 while loading, then 7500; listening 2000 + 1900 for the language identifier, 12 Dec)
best = None
for voice, mt, asr in itertools.product(util, repeat=3):
    if any(sum(n for g, n in zip((voice, mt, asr), NEED) if g == k) > free[k] - 200 for k in util):
        continue
    cost = 1.5 * util[voice] + util[asr] + 0.5 * util[mt] + 25 * (voice == asr) + 30 * (voice == mt) + 5 * (asr == mt)
    if best is None or cost < best[0]:
        best = cost, voice, mt, asr
print(*(best or [0])[1:])'
}

case "${1:-}" in
  start)
    shift
    if tmux has-session -t =sfcall 2>/dev/null && grep -q "engine ready" "$LOG/server.log"; then
      echo "already running on port $PORT"; exit 0
    fi
    tmux kill-session -t =sfcall 2>/dev/null
    if ss -ltn | grep -q ":$PORT "; then echo "port $PORT is taken (PORT=8771 $0 start)"; exit 1; fi
    ours > "$PAUSED"
    [ -s "$PAUSED" ] && kill -STOP $(cat "$PAUSED") && echo "paused training: $(tr '\n' ' ' < "$PAUSED")"
    PICK=$(pick)
    if [ -z "$PICK" ] && [ -s "$PAUSED" ]; then      # a paused job keeps its GPU memory
      echo "no room beside the paused training: ending it (start it again after the call)"
      kill -9 $(cat "$PAUSED"); : > "$PAUSED"; sleep 5
      PICK=$(pick)
    fi
    [ -z "$PICK" ] && { echo "not enough free GPU memory for the relay"; "$0" stop; exit 1; }
    read -r T O A <<< "$PICK"
    echo "voice on GPU$T, listening on GPU$A, translation and lips on GPU$O"
    : > "$LOG/server.log"
    tmux new-session -d -s sfcall "bash -c 'source ~/semface/env.sh; cd ~/semface; python -m semface.server --port $PORT --no-rtc --asr-device cuda:$A --mt-device cuda:$O --mouth-device cuda:$O --tts-devices cuda:$T --log-dir $LOG $* >> $LOG/server.log 2>&1'"
    for i in $(seq 1 60); do
      grep -q "engine ready" "$LOG/server.log" && { echo "ready on port $PORT"; exit 0; }
      grep -q "Traceback" "$LOG/server.log" && break
      tmux has-session -t =sfcall 2>/dev/null || break
      sleep 3
    done
    echo "did not start:"; tail -5 "$LOG/server.log"
    "$0" stop
    exit 1 ;;
  stop)
    tmux kill-session -t =sfcall 2>/dev/null && echo "relay stopped"
    grep -q "clause" "$LOG/server.log" 2>/dev/null && cp "$LOG/server.log" "$LOG/call_$(date -r "$LOG/server.log" +%m%d_%H%M).log"
    if [ -s "$PAUSED" ]; then
      kill -CONT $(cat "$PAUSED") 2>/dev/null
      echo "training resumed: $(tr '\n' ' ' < "$PAUSED")"
      : > "$PAUSED"
    fi ;;
  status)
    tmux has-session -t =sfcall 2>/dev/null && echo "relay running on port $PORT" || echo "relay not running"
    [ -s "$PAUSED" ] && echo "paused training: $(tr '\n' ' ' < "$PAUSED")"
    nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
    tail -3 "$LOG/server.log" 2>/dev/null | cut -c1-160 ;;
  *) echo "usage: $0 start [relay options] | stop | status"; exit 2 ;;
esac
