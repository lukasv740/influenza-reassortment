"""
Generate positive and negative pairs from SPLASH intra reads.
Positives are generated first, and then negatives are randomly generated and compared to positives.
Run by python src/generate_pos_neg.py {strain} <pairs_input> --kind inter
"""

from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ARM1_COLS = ["chrom1", "start1", "end1"]
ARM2_COLS = ["chrom2", "start2", "end2"]
PAIR_COLS = ARM1_COLS + ARM2_COLS


def pair_keys(df: pd.DataFrame) -> set:
    """ Set of pairs in both directions, to remove duplicates and treat as unique interactions. """
    fwd = map(tuple, df[PAIR_COLS].values)
    rev = map(tuple, df[ARM2_COLS + ARM1_COLS].values)
    return set(fwd) | set(rev)


def make_positives(pairs_df: pd.DataFrame) -> pd.DataFrame:
    """
    Builds positives from SPLASH data pairs (inter or intra).
    Right now builds only unique ones, later I can add additional filtering criteria.
    """

    pos_df = pairs_df.drop_duplicates(subset=PAIR_COLS).reset_index(drop=True)
    return pos_df


def make_negatives(pos_df: pd.DataFrame, kind: str, seed: int = 42, max_rounds: int = 10) -> pd.DataFrame:
    """
    Random shuffling of arm1/arm2 of positives independently. Keeps only that are not positive in neither orientation.
    """
    rng = np.random.default_rng(seed)
    pos_keys = pair_keys(pos_df)
    needed = len(pos_df)

    neg_df = pd.DataFrame(columns=PAIR_COLS)

    for _ in range(max_rounds):
        if len(neg_df) >= needed:
            break
        
        arm1 = pos_df[ARM1_COLS].sample(n=needed, replace=True, random_state=int(rng.integers(1e9))).reset_index(drop=True)
        arm2 = pos_df[ARM2_COLS].sample(n=needed, replace=True, random_state=int(rng.integers(1e9))).reset_index(drop=True)
        cand = pd.concat([arm1, arm2], axis=1)

        # Filter arms generated during random shuffling according to inter/intra kind
        if kind == "inter":
            cand = cand[cand["chrom1"] != cand["chrom2"]]
        else:
            cand = cand[cand["chrom1"] == cand["chrom2"]]

        # Drop real positives that might have been generated
        is_pos = [k in pos_keys for k in map(tuple, cand[PAIR_COLS].values)]
        cand = cand[~np.array(is_pos, dtype=bool)]

        neg_df = pd.concat([neg_df, cand], ignore_index=True)
        neg_df = neg_df.drop_duplicates(subset=PAIR_COLS)

    neg_df = neg_df.head(needed).reset_index(drop=True)

    if len(neg_df) < needed:
        print(f"WARNING: only {len(neg_df)}/{needed} negatives after {max_rounds} rounds.")
    
    return neg_df


def generate_pos_neg(strain: str, pairs_input: Path, output_dir: Path, kind: str = "inter", seed: int = 42, max_rounds: int = 10):
    print(f"Generating {kind} positives/negatives for {strain} from: {pairs_input}")

    pairs_df = pd.read_csv(pairs_input, keep_default_na=False)

    output_dir.mkdir(parents=True, exist_ok=True)

    # Positives
    pos_df = make_positives(pairs_df)
    pos_file = output_dir / f"{strain}_splash_{kind}_pos.csv"
    pos_df.to_csv(pos_file, index=False, header=True)
    print(f"{strain} {kind}     reads={len(pairs_df)}   positives={len(pos_df)}")
    print(f"Saved: {pos_file}")

    # Negatives
    neg_df = make_negatives(pos_df, kind, seed, max_rounds)
    neg_file = output_dir / f"{strain}_splash_{kind}_neg.csv"
    neg_df.to_csv(neg_file, index=False, header=True)
    print(f"{strain} {kind}     negatives={len(neg_df)}")
    print(f"Saved: {neg_file}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate positive and negative pairs from SPLASH inter/intra reads"
    )

    parser.add_argument("strain", help="Strain label used in output names (i.e. wsn/pr8)")
    parser.add_argument("pairs_input", type=Path, help="Intra or inter CSV")
    parser.add_argument("--kind", choices=["inter", "intra"], default="inter", help="Pair type (default: inter)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for random shuffling (default: 42)")
    parser.add_argument("--max_rounds", type=int, default=10, help="Max shuffling rounds (default: 10)")
    parser.add_argument("--output_dir", type=Path, default=Path("data/interim/unmapped"), help="Output dir (default: data/interim/unmapped)")
    
    args = parser.parse_args()
    generate_pos_neg(args.strain, args.pairs_input, args.output_dir, args.kind, args.seed, args.max_rounds)

if __name__ == "__main__":
    main()