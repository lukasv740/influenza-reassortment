#!/bin/bash
#SBATCH --job-name=pos_neg
#SBATCH --output=pos_neg%j.log
#SBATCH --ntasks=1
#SBATCH --time=00:10:00
#SBATCH --mem=4G

echo "==========================================="
echo "GENERATE POSITIVES / NEGATIVES"
echo "==========================================="

# Go to project root
cd "$SLURM_SUBMIT_DIR"

# Source and activate mamba
source /biohpc/apps/miniforge3/etc/profile.d/mamba.sh
mamba activate influenza-reassortment

UNMAPPED_DIR=data/interim/unmapped

for STRAIN in wsn pr8; do
    python src/generate_pos_neg.py "$STRAIN" \
        "$UNMAPPED_DIR/${STRAIN}_splash_inter.csv" \
        --kind inter
done

echo "Positive/negative generation completed!"