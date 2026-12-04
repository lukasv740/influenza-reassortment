#!/bin/bash
#SBATCH --job-name=preprocess
#SBATCH --output=preprocess_%j.log
#SBATCH --partition=htc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:45:00
#SBATCH --mem=4G

# Data preprocessing pipeline: GenBank -> train/test CSVs.
#
# Usage:
#   sbatch preprocess_pipeline.sh        # run all steps
#   sbatch preprocess_pipeline.sh 3      # resume from step 3 (generate_pos_neg)
#
# Steps:
#   1 genbank_to_fasta   2 split_intra_inter   3 generate_pos_neg
#   4 map_sequences      5 build_dataset

set -euo pipefail   # stop pipeline in case of failure

START=${1:-1}
STRAINS=(wsn pr8)
KIND=inter

REF_DIR=data/reference
RAW_DIR=data/raw
UNMAPPED_DIR=data/interim/unmapped
MAPPED_DIR=data/interim/mapped

cd "$SLURM_SUBMIT_DIR"
source /biohpc/apps/miniforge3/etc/profile.d/mamba.sh
mamba activate influenza-reassortment

require() {   # fail early with a clear message if an input is missing
    for f in "$@"; do
        [[ -f "$f" ]] || { echo "ERROR: missing input $f" >&2; exit 1; }
    done
}

step1() {
    echo ">>> [1/5] GenBank to FASTA"
    require "$REF_DIR/wsn.gb" "$REF_DIR/pr8.gb"
    python src/genbank_to_fasta.py "$REF_DIR/wsn.gb" "$REF_DIR/pr8.gb"
}

step2() {
    echo ">>> [2/5] Split SPLASH into intra / inter"
    local wsn_bedpe="$RAW_DIR/SRR6388155_SPLASH_WSN_ligase_2.hybrids.bedpe"
    local pr8_bedpe="$RAW_DIR/SRR7350059_SPLASH_PR8_ligase.hybrids.bedpe"
    require "$wsn_bedpe" "$pr8_bedpe"
    python src/split_intra_inter.py wsn "$wsn_bedpe"
    python src/split_intra_inter.py pr8 "$pr8_bedpe"
}

step3() {
    echo ">>> [3/5] Generate positives / negatives"
    for STRAIN in "${STRAINS[@]}"; do
        local in="$UNMAPPED_DIR/${STRAIN}_splash_${KIND}.csv"
        require "$in"
        python src/generate_pos_neg.py "$STRAIN" "$in" --kind "$KIND"
    done
}

step4() {
    echo ">>> [4/5] Map pairs to reference sequences"
    for STRAIN in "${STRAINS[@]}"; do
        local fasta="$REF_DIR/${STRAIN}_segments.fasta"
        local pos="$UNMAPPED_DIR/${STRAIN}_splash_${KIND}_pos.csv"
        local neg="$UNMAPPED_DIR/${STRAIN}_splash_${KIND}_neg.csv"
        require "$fasta" "$pos" "$neg"
        python src/map_sequences.py "$fasta" "$pos" "$neg"
    done
}

step5() {
    echo ">>> [5/5] Build train / test datasets"
    for STRAIN in "${STRAINS[@]}"; do
        local pos="$MAPPED_DIR/${STRAIN}_splash_${KIND}_pos_mapped.csv"
        local neg="$MAPPED_DIR/${STRAIN}_splash_${KIND}_neg_mapped.csv"
        require "$pos" "$neg"
        python src/build_dataset.py "${STRAIN}_${KIND}" "$pos" "$neg"
    done
}

echo "==========================================="
echo "PREPROCESSING PIPELINE (starting at step $START)"
echo "Job $SLURM_JOB_ID on $(hostname), $(date)"
echo "==========================================="

for i in $(seq "$START" 5); do
    SECONDS=0
    "step$i"
    echo "    done in ${SECONDS}s"
    echo
done

echo "Preprocessing completed! $(date)"