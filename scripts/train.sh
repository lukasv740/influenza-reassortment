#!/bin/bash
#SBATCH --job-name=rnaernie_full
#SBATCH --output=rnaernie_full%j.log
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=11G
#SBATCH --time=24:00:00

set -euo pipefail                      # stop on first error

echo "==========================================="
echo "RNAERNIE -- FULL RUN"
echo "==========================================="

# Go to project root
cd "$SLURM_SUBMIT_DIR"

# Source and activate mamba
source /biohpc/apps/miniforge3/etc/profile.d/mamba.sh
mamba activate influenza-reassortment

export HF_HOME="$PWD/.cache/huggingface"

python -c "import torch; print('torch', torch.__version__, '| cuda build:', torch.version.cuda)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "No GPU visible!"

DATA_DIR=data/processed/datasets
NAME=wsn_inter

EPOCHS=3
BATCH_SIZE=16
LR=2e-5

# Subset size. Empty for the whole training, specific number for no of ruws.
MAX_TRAIN=

# Output dir carries the Job ID
OUTPUT_DIR="models/rnaernie_${NAME}_${SLURM_JOB_ID}"

echo "Output: $OUTPUT_DIR"
echo "Epochs: $EPOCHS   Batch: $BATCH_SIZE   LR: $LR   max_train: ${MAX_TRAIN:-all}"

python src/train.py \
    "$DATA_DIR/${NAME}_train.csv" \
    "$DATA_DIR/${NAME}_test.csv" \
    --output_dir "$OUTPUT_DIR" \
    "${SUBSET_ARG[@]}" \
    --epochs "$EPOCHS" \
    --batch_size "$BATCH_SIZE" \
    --lr "$LR" \
    --eval_every 1

echo "Full run completed!"