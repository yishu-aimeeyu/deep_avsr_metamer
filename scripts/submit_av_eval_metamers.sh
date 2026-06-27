#!/bin/bash
#SBATCH --job-name=av_metamers
#SBATCH --output=/home/aimeeyu/mms_project/out/av_metamers_%j.out
#SBATCH --error=/home/aimeeyu/mms_project/out/av_metamers_%j.err
#SBATCH --partition=mit_normal_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --time=4:00:00

# ---------------------------------------------------------------------------
# AV eval-subset metamer run (resumable via progress.jsonl).
# Runs inside a tmux session on the compute node so you can attach live:
#
#   ssh $(cat /tmp/av_metamers_node.txt)
#   tmux attach -t av_metamers
#
# Monitor without attaching:
#   tail -f /orcd/data/jhm/001/urops/aimee_yu/results/avsr_eval_metamers/run.log
# ---------------------------------------------------------------------------

set -euo pipefail

NODE=$(hostname)
SESSION="av_metamers"
PROJ="/home/aimeeyu/mms_project"
OUT_ROOT="/orcd/data/jhm/001/urops/aimee_yu/results/avsr_eval_metamers"
PY="/home/aimeeyu/.conda/envs/mms/bin/python"

echo "=== av_metamers sbatch started ==="
echo "Node     : $NODE"
echo "Job ID   : $SLURM_JOB_ID"
echo "Date     : $(date)"
echo "To attach: ssh $NODE then: tmux attach -t $SESSION"
echo ""

# Save node name so the submit script can print it
echo "$NODE" > /tmp/av_metamers_node.txt

# Load CUDA environment
module load cuda/13.1.0
module load cudnn/9.8.0.87-cuda12

# Verify GPU is visible
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

mkdir -p "$OUT_ROOT" /home/aimeeyu/mms_project/out

# Launch the Python job inside a tmux session (line-buffered so tee is live)
CMD="cd $PROJ/scripts && \
     module load cuda/13.1.0 cudnn/9.8.0.87-cuda12 2>/dev/null; \
     stdbuf -oL $PY run_av_eval_metamers.py 2>&1 | tee -a $OUT_ROOT/tmux_console.log; \
     echo '=== job exited (code '\$?') at '\$(date)' ==='; \
     exec bash"

tmux new-session -d -s "$SESSION" bash -c "$CMD"

echo "tmux session '$SESSION' started on $NODE"
echo ""

# Keep the SLURM job alive for as long as tmux session runs
while tmux has-session -t "$SESSION" 2>/dev/null; do
    sleep 30
done

echo "=== tmux session ended; job exiting ==="
echo "Date: $(date)"
