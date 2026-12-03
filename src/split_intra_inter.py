"""
Takes BEDPE input, splits data into intra and inter segment reads
Run by python src/split_intra_inter.py {strain} <bedpe_input>
"""

from pathlib import Path
import argparse
import pandas as pd

BEDPE_COLS = [
    "chrom1", "start1", "end1", "chrom2", "start2", "end2",
    "name", "score", "strand1", "strand2"
]

KEEP_COLS = [
    "chrom1", "start1", "end1", "chrom2", "start2", "end2"
]

def split_splash(strain: str, bedpe_input: Path, output_dir: Path):
    print(f"Splitting {strain} into intra/inter pairs from: {bedpe_input}")

    splash = pd.read_csv(bedpe_input, sep="\t", names=BEDPE_COLS,keep_default_na=False)[KEEP_COLS]

    # Split intra and inter pairs according to chrom match
    intra = splash[splash["chrom1"] == splash["chrom2"]]
    inter = splash[splash["chrom1"] != splash["chrom2"]]

    print(f"{strain}    all={len(splash)}   intra={len(intra)}  inter={len(inter)}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # File names
    outputs = {
        "all": splash,
        "intra": intra,
        "inter": inter
    }

    for suffix, df in outputs.items():
        out_file = output_dir / f"{strain}_splash_{suffix}.csv"
        df.to_csv(out_file, index=False, header=True)
        print(f"Saved: {out_file}")

def main():
    parser = argparse.ArgumentParser(
        description="Split SPLASH BEDPE into intra and inter segment pairs"
    )

    parser.add_argument("strain", help="Strain label used in output names (i.e. wsn/pr8)")
    parser.add_argument("bedpe_input", type=Path, help="SPLASH .bedpe file")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("data/interim/unmapped"),
        help="Output dir (default: data/interim/unmapped"
    )

    args = parser.parse_args()
    split_splash(args.strain, args.bedpe_input, args.output_dir)

if __name__ == "__main__":
    main()