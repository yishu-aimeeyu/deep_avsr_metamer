#!/bin/bash
#SBATCH --job-name=av_met_refinit
#SBATCH --output=/home/aimeeyu/mms_project/out/av_met_refinit_%j.out
#SBATCH --error=/home/aimeeyu/mms_project/out/av_met_refinit_%j.err
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=6:00:00

# ---------------------------------------------------------------------------
# AV eval-subset metamer run — ref init, 1000 iters.
# Initialises from the real audio STFT rather than Gaussian noise, giving the
# optimizer a much better starting point for deep layers.
#
# To attach live:
#   ssh $(cat /tmp/av_met_refinit_node.txt)
#   tmux attach -t av_met_refinit
#
# Monitor without attaching:
#   tail -f /orcd/data/jhm/001/urops/aimee_yu/results/avsr_eval_metamers_refinit/run.log
# ---------------------------------------------------------------------------

set -euo pipefail

NODE=$(hostname)
SESSION="av_met_refinit"
PROJ="/home/aimeeyu/mms_project"
OUT_ROOT="/orcd/data/jhm/001/urops/aimee_yu/results/avsr_eval_metamers_refinit"
PY="/home/aimeeyu/.conda/envs/mms/bin/python"

echo "=== av_met_refinit sbatch started ==="
echo "Node     : $NODE"
echo "Job ID   : $SLURM_JOB_ID"
echo "Date     : $(date)"
echo "To attach: ssh $NODE then: tmux attach -t $SESSION"
echo ""

echo "$NODE" > /tmp/av_met_refinit_node.txt

module load cuda/13.1.0
module load cudnn/9.8.0.87-cuda12

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

mkdir -p "$OUT_ROOT" /home/aimeeyu/mms_project/out

CMD="cd $PROJ/scripts && \
     module load cuda/13.1.0 cudnn/9.8.0.87-cuda12 2>/dev/null; \
     stdbuf -oL $PY run_av_eval_metamers.py \
         --init ref \
         --n-iters 1000 \
         --out-root $OUT_ROOT \
         2>&1 | tee -a $OUT_ROOT/tmux_console.log; \
     echo '=== job exited (code '\$?') at '\$(date)' ==='; \
     exec bash"

tmux new-session -d -s "$SESSION" bash -c "$CMD"

echo "tmux session '$SESSION' started on $NODE"
echo ""

while tmux has-session -t "$SESSION" 2>/dev/null; do
    sleep 30
done

echo "=== tmux session ended; job exiting ==="
echo "Date: $(date)"
