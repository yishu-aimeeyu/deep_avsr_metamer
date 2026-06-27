#!/bin/bash
#SBATCH --job-name=avsr_audio_only_42nat
#SBATCH --output=/home/aimeeyu/mms_project/out/audio_only_42nat_%j.out
#SBATCH --error=/home/aimeeyu/mms_project/out/audio_only_42nat_%j.err
#SBATCH --partition=ou_bcs_low
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --cpus-per-task=4
#SBATCH --time=1:00:00

echo "Starting audio-only deep AVSR on 42 natural sounds"
echo "Node: $(hostname)"
echo "Date: $(date)"

module load cuda/13.1.0
module load cudnn/9.8.0.87-cuda12

source /orcd/software/core/001/pkg/miniforge/25.11.0-0/etc/profile.d/conda.sh
conda activate mms

cd /home/aimeeyu/mms_project/scripts
python run_audio_only_42_natural.py

echo "Done. $(date)"
