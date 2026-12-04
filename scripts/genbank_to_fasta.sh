#!/bin/bash
#SBATCH --job-name=genbank_fasta
#SBATCH --output=genbank_fasta%j.log
#SBATCH --ntasks=1
#SBATCH --time=00:01:00
#SBATCH --mem=500M

echo "==========================================="
echo "GENBANK TO FASTA"
echo "==========================================="

# Go to project root
cd "$SLURM_SUBMIT_DIR"

# Source and activate mamba
source /biohpc/apps/miniforge3/etc/profile.d/mamba.sh
mamba activate influenza-reassortment

# Python script
python src/genbank_to_fasta.py \
    data/reference/wsn.gb \
    data/reference/pr8.gb

echo "Fasta conversion completed!"
