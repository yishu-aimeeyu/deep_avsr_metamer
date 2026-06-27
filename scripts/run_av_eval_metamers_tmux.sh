#!/bin/bash
# Launch the AV eval-subset metamer run inside a detached tmux session so it
# survives SSH disconnects. Progress streams to the terminal AND to a log file;
# the Python job is resumable (progress.jsonl), so re-running this script after
# an interruption picks up where it left off.
#
# Usage:
#   bash run_av_eval_metamers_tmux.sh            # full run
#   bash run_av_eval_metamers_tmux.sh --limit-stim 2   # smoke test (passes args through)
#
# Watch progress:
#   tmux attach -t av_metamers          # live view (detach: Ctrl-b then d)
#   tail -f /orcd/data/jhm/001/urops/aimee_yu/results/avsr_eval_metamers/run.log
#
# Stop:
#   tmux kill-session -t av_metamers

set -euo pipefail

SESSION="av_metamers"
PROJ="/home/aimeeyu/mms_project"
OUT_ROOT="/orcd/data/jhm/001/urops/aimee_yu/results/avsr_eval_metamers"
PY="/home/aimeeyu/.conda/envs/mms/bin/python"
EXTRA_ARGS="$*"

mkdir -p "$OUT_ROOT"

if tmux has-session -t "$SESSION" 2>/dev/null; then
    echo "tmux session '$SESSION' already exists."
    echo "  Attach:  tmux attach -t $SESSION"
    echo "  Kill:    tmux kill-session -t $SESSION"
    exit 1
fi

# stdbuf -oL keeps stdout line-buffered so 'tee' shows live progress.
CMD="cd $PROJ/scripts && stdbuf -oL $PY run_av_eval_metamers.py $EXTRA_ARGS 2>&1 | tee -a $OUT_ROOT/tmux_console.log; \
echo '=== job exited (code '\$?') at '\$(date)' ==='; exec bash"

tmux new-session -d -s "$SESSION" "$CMD"

echo "Launched metamer run in tmux session '$SESSION'."
echo "  Args passed : ${EXTRA_ARGS:-<none>}"
echo "  Live view   : tmux attach -t $SESSION    (detach with Ctrl-b then d)"
echo "  Tail log    : tail -f $OUT_ROOT/run.log"
echo "  Resume      : just re-run this script; finished clips are skipped"
echo "  Stop        : tmux kill-session -t $SESSION"
