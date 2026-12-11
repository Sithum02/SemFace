#!/bin/bash
# The translation relay for a call, on the GPU server: pauses our own training jobs while it runs (beside one, the
# voice comes 4-5 s later), and resumes them after.
#   bash ~/semface/tools/relay_call.sh start     # ~1 min; ready when it says so
#   bash ~/semface/tools/relay_call.sh status
#   bash ~/semface/tools/relay_call.sh stop      # always, after the call
# The voice goes on the GPU that is least busy then (teammates use them too), and listening, translation and lips on
# the next; if teammates keep that one busy, listening shares the first (11 Dec, GPU0 at 95 %: phrases heard after
# 6.5 s instead of 7.5 s). Port 8770 (PORT=... to change). More relay options go after "start". If the laptop's connection drops, the
# relay keeps running, and "stop" still works later.
set -u
PORT=${PORT:-8770}
LOG=~/semface/outputs/relay_call
PAUSED=$LOG/paused.txt
JOBS='train\.refiner\.train|train\.audio\.(mt_finetune|mt_clause_kd|mt_distill|mouth_train|asr_stream_eval|asr_kd)'
mkdir -p "$LOG"

ours() {   # our training processes that use a GPU
  nvidia-smi --query-compute-apps=pid --format=csv,noheader | while read -r pid; do
    ps -o user=,args= -p "$pid" 2>/dev/null | grep -qE "^$USER .*($JOBS)" && echo "$pid"
  done | sort -u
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
    read -r T O A < <(                        # the two least busy GPUs with room: 9.5 GB for the voice, 6 GB for the rest
      for i in 1 2 3; do sleep 2; nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits; done |
      awk -F', ' '{u[$1] += $2 / 3; free[$1] = $3}
        END {t = -1; o = -1
             for (g in u) if (free[g] > 9500 && (t < 0 || u[g] < u[t])) t = g
             for (g in u) if (g != t && free[g] > 6000 && (o < 0 || u[g] < u[o])) o = g
             if (o < 0) o = t
             print t, o, (u[o] > 30 ? t : o); printf "GPU use by others: " > "/dev/stderr"
             for (g = 0; g < 3; g++) printf "%d: %d %%  ", g, u[g] > "/dev/stderr"; print "" > "/dev/stderr"}')
    if [ "$T" = -1 ]; then echo "no GPU has 9.5 GB free"; "$0" stop; exit 1; fi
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
