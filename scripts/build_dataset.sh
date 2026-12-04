#!/bin/bash
#SBATCH --job-name=build_dataset
#SBATCH --output=build_dataset_%j.log
#SBATCH --partition=htc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --mem=4G

echo "==========================================="
echo "BUILD TRAIN / TEST DATASETS"
echo "==========================================="

cd "$SLURM_SUBMIT_DIR"

source /biohpc/apps/miniforge3/etc/profile.d/mamba.sh
mamba activate influenza-reassortment

MAPPED_DIR=data/interim/mapped

for STRAIN in wsn pr8; do
    POS="$MAPPED_DIR/${STRAIN}_splash_inter_pos_mapped.csv"
    NEG="$MAPPED_DIR/${STRAIN}_splash_inter_neg_mapped.csv"

    for f in "$POS" "$NEG"; do
        [[ -f "$f" ]] || { echo "ERROR: missing input $f" >&2; exit 1; }
    done

    python src/build_dataset.py "${STRAIN}_inter" "$POS" "$NEG"
done

echo "Dataset building completed!"