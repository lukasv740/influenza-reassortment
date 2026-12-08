#!/bin/bash
#SBATCH --job-name=rnaernie_quick
#SBATCH --output=rnaernie_quick%j.log
#SBATCH --ntasks=1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=11G
#SBATCH --time=00:30:00


set -euo pipefail                      # stop on first error

echo "==========================================="
echo "RNAERNIE -- QUICK TEST"
echo "==========================================="

# Go to project root
cd "$SLURM_SUBMIT_DIR"

# Source and activate mamba
source /biohpc/apps/miniforge3/etc/profile.d/mamba.sh
mamba activate influenza-reassortment

export HF_HOME="$PWD/.cache/huggingface"

python -c "import torch; print('torch', torch.__version__, '| cuda build:', torch.version.cuda)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "No GPU visible (CPU run)"

DATA_DIR=data/processed/datasets
NAME=wsn_inter

# Small and fast: enough to prove the pipeline runs end to end.
# --overwrite so repeated smoke tests reuse the same directory.
python src/train.py \
    "$DATA_DIR/${NAME}_train.csv" \
    "$DATA_DIR/${NAME}_test.csv" \
    --output_dir "models/smoke_${NAME}" \
    --max_train 500 \
    --max_test 200 \
    --epochs 1 \
    --batch_size 16 \
    --overwrite

echo "Quick test completed!"