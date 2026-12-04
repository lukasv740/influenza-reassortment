#!/bin/bash
#SBATCH --job-name=split_splash
#SBATCH --output=split_splash%j.log
#SBATCH --ntasks=1
#SBATCH --time=00:05:00
#SBATCH --mem=2G

echo "==========================================="
echo "SPLIT SPLASH INTO INTRA / INTER"
echo "==========================================="

# Go to project root
cd "$SLURM_SUBMIT_DIR"

# Source and activate mamba
source /biohpc/apps/miniforge3/etc/profile.d/mamba.sh
mamba activate influenza-reassortment

SPLASH_DIR=data/raw

# Python script
python src/split_intra_inter.py wsn \
    "$SPLASH_DIR/SRR6388155_SPLASH_WSN_ligase_2.hybrids.bedpe"

python src/split_intra_inter.py pr8 \
    "$SPLASH_DIR/SRR7350059_SPLASH_PR8_ligase.hybrids.bedpe"

echo "Intra/inter split completed!"