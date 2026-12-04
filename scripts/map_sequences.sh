#!/bin/bash
#SBATCH --job-name=map_seq
#SBATCH --output=map_seq%j.log
#SBATCH --ntasks=1
#SBATCH --time=00:10:00
#SBATCH --mem=4G

echo "==========================================="
echo "MAP PAIRS TO REFERENCE SEQUENCES"
echo "==========================================="

# Go to project root
cd "$SLURM_SUBMIT_DIR"

# Source and activate mamba
source /biohpc/apps/miniforge3/etc/profile.d/mamba.sh
mamba activate influenza-reassortment

REF_DIR=data/reference
UNMAPPED_DIR=data/interim/unmapped
KIND=inter

for STRAIN in wsn pr8; do
    python src/map_sequences.py \
        "$REF_DIR/${STRAIN}_segments.fasta" \
        "$UNMAPPED_DIR/${STRAIN}_splash_${KIND}_pos.csv" \
        "$UNMAPPED_DIR/${STRAIN}_splash_${KIND}_neg.csv"
done

echo "Sequence mapping completed!"