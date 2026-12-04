"""
Combine mapped positive/negative pairs and label them (1/0) and split into train/test.
Run by python src/build_dataset.py {name} <pos_input> <neg_input>
"""

from pathlib import Path
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split

# Helper function
def label_and_combine(pos_input: Path, neg_input: Path) -> pd.DataFrame:
    """ Loads pos/neg mapped CSVs, labels them 1/0 and combines """
    pos_df = pd.read_csv(pos_input, keep_default_na=False)
    neg_df = pd.read_csv(neg_input, keep_default_na=False)

    pos_df["label"] = 1
    neg_df["label"] = 0

    return pd.concat([pos_df, neg_df], ignore_index=True)

# Main function
def build_dataset(name: str, pos_input: Path, neg_input: Path, output_dir: Path, test_size: float=0.2, seed: int=42) -> tuple[pd.DataFrame, pd.DataFrame]:
    print(f"Building {name} train/test dataset")

    combined = label_and_combine(pos_input, neg_input)
    n_pos = int(combined["label"].sum())
    print(f"{name} total={len(combined)} pos={n_pos} neg={len(combined) - n_pos}")

    train_df, test_df = train_test_split(
        combined, test_size=test_size, random_state=seed,
        stratify=combined["label"], shuffle=True    # stratify keeps the same pos/neg ratio in both sets
    )
    print(f"{name} train={len(train_df)} test={len(test_df)}")

    # Save output
    output_dir.mkdir(parents=True, exist_ok=True)
    for part, df in (("train", train_df), ("test", test_df)):
        out_path = output_dir / f"{name}_{part}.csv"
        df.to_csv(out_path, index=False, header=True)
        print(f"File saved at {out_path}")
    
    return train_df, test_df

def main():
    parser =argparse.ArgumentParser(
        description="Combine pos/neg mapped pairs and split into train/test"
    )

    parser.add_argument("name", help="Dataset name used in output files (i.e. wsn_inter)")
    parser.add_argument("pos_input", type=Path, help="Mapped positivies CSV")
    parser.add_argument("neg_input", type=Path, help="Mapped negative CSV")
    parser.add_argument("--test_size", type=float, default=0.2, help="Test fraction (default: 0.2)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--output_dir", type=Path, default=Path("data/processed/datasets"), help="Output dir (default: data/processed/datasets)")

    args = parser.parse_args()
    build_dataset(args.name, args.pos_input, args.neg_input, args.output_dir, args.test_size, args.seed)

if __name__ == "__main__":
    main()