"""
Map pair coordiantes to sequences from a reference Fasta files.
Run by python src/map_sequences.py <fasta_input> <pairs_input>
"""

from pathlib import Path
import argparse
import pandas as pd
from Bio import SeqIO

COORD_COLS = ["chrom1", "start1", "end1", "seq1", "chrom2", "start2", "end2", "seq2"]

# Helper functions
def load_reference(fasta_input: Path) -> dict:
    """ Loads Fasta into {segment: sequence} """
    ref = {}
    for rec in SeqIO.parse(fasta_input, "fasta"):
        ref[rec.id] = str(rec.seq).upper()
    return ref

def check_segments(df: pd.DataFrame, ref:dict):
    """ Checks if BEDPE and Ref segments match"""
    used = set(df["chrom1"]) | set(df["chrom2"])
    missing = sorted(used - set(ref))
    if missing:
        raise ValueError(f"Segments not in reference: {missing}. "
                        f"Reference has: {sorted(ref)}")

def get_seq(ref: dict, chrom: str, start: int, end: int) -> str:
    """ Returns the sequence of one arm """
    return ref[chrom][start:end]

def add_seq(df: pd.DataFrame, ref: dict) -> pd.DataFrame:
    """ Copies df and adds the extracted sequence for each arm of each row """
    df = df.copy()
    df["seq1"] = df.apply(lambda r: get_seq(ref, r["chrom1"], r["start1"], r["end1"]), axis=1)
    df["seq2"] = df.apply(lambda r: get_seq(ref, r["chrom2"], r["start2"], r["end2"]), axis=1)
    return df

def drop_bad_coords(df: pd.DataFrame) -> pd.DataFrame:
    """ Drops rows whose sequence is shorter than end-start. """
    good1 = df["seq1"].str.len() == df["end1"] - df["start1"]
    good2 = df["seq2"].str.len() == df["end2"] - df["start2"]
    good = good1 & good2

    dropped = (~good).sum()
    if dropped:
        print(f"Dropping {dropped} pairs with coordinates outside the reference.")

    return df[good].reset_index(drop=True)

# Main function
def map_pairs_to_seq(pairs_input: Path, ref: dict, output_dir: Path) -> pd.DataFrame:
    print(f"Mapping sequences for {pairs_input.name}")

    # Load data
    pairs = pd.read_csv(pairs_input, keep_default_na=False)

    # Extract sequences
    check_segments(pairs, ref)
    mapped = add_seq(pairs, ref)
    mapped = drop_bad_coords(mapped)
    mapped = mapped[COORD_COLS]

    # Save output
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{pairs_input.stem}_mapped.csv"
    mapped.to_csv(out_path, index=False, header=True)

    print(f"{pairs_input.stem}: {len(mapped)} pairs mapped")
    print(f"File saverd at {out_path}\n")

    return mapped

def main():
    parser = argparse.ArgumentParser(
        description="Map pair coordinates to sequences from a reference Fasta"
    )

    parser.add_argument("fasta_input", type=Path, help="Reference Fasta file")
    parser.add_argument("pairs_input", type=Path, nargs="+", help="One or more pair CSVs (pos and neg of the same strain)")
    parser.add_argument("--output_dir", type=Path, default=Path("data/interim/mapped"), help="Output dir (default: data/interim/mapped)")

    args = parser.parse_args()

    ref = load_reference(args.fasta_input)
    print(f"\nLoaded reference: {args.fasta_input.name} ({len(ref)} segments)\n")

    for pairs_input in args.pairs_input:
        map_pairs_to_seq(pairs_input, ref, args.output_dir)

if __name__ == "__main__":
    main()