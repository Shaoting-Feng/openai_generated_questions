#!/usr/bin/env bash
# Watch for dead GPU slots and stale tasks. Logs every minute. Restarts the
# whole orchestrator if the runner count drops below the GPU pool size for
# 3 consecutive minutes (i.e. a crash that the worker pool didn't recover from).

LOG=/home/shaoting/openai_generated_questions/qwen3_32b_thinking_0429/logs/health.log
ORCH=/home/shaoting/openai_generated_questions/qwen3_32b_thinking_0429/orchestrator.sh
EXPECTED=6           # number of GPUs in the worker pool
STALE_GRACE=3        # consecutive minutes below EXPECTED before restart

log() { printf "[%s] %s\n" "$(date +"%Y-%m-%d %H:%M:%S")" "$*" >> "$LOG"; }

below_count=0
log "watchdog start; expected=$EXPECTED runners, restart after $STALE_GRACE consecutive minutes below"

while :; do
  runners=$(pgrep -f "run_kvpress_thinking.py" | wc -l)
  active_gpus=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>1000{c++} END{print c+0}')
  if [ "$runners" -lt "$EXPECTED" ]; then
    below_count=$((below_count+1))
    log "BELOW: runners=$runners active_gpus=$active_gpus (consecutive=$below_count/$STALE_GRACE)"
  else
    if [ "$below_count" -gt 0 ]; then
      log "RECOVERED: runners=$runners"
    fi
    below_count=0
  fi

  if [ "$below_count" -ge "$STALE_GRACE" ]; then
    log "RESTARTING orchestrator (runners stuck at $runners < $EXPECTED for $below_count min)"
    # Nuke kvpress sweep only — leave health watchdog and other daemons alone
    for p in $(pgrep -f "orchestrator.sh|run_kvpress_qwen3_32b.sh|run_kvpress_thinking.py"); do
      kill -KILL "$p" 2>/dev/null
    done
    sleep 5
    setsid "$ORCH" </dev/null >/dev/null 2>&1 &
    log "orchestrator restarted"
    below_count=0
    sleep 60
  fi

  sleep 60
done
