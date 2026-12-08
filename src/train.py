"""
RnaErnieForSequencePrediction (sequence classification) on seq1/seq2/label and evaluate on a held-out test set.

Run by:
    python src/train.py <train_csv> <test_csv> --output_dir models/run_name
    python src/train.py ... --max_train 500 --epochs 1      # smoke test
"""

import argparse
import json
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from multimolecule import RnaTokenizer, RnaErnieForSequencePrediction

MODEL_NAME = "multimolecule/rnaernie"
_T0 = time.time()


def SECONDS_fmt() -> str:
    """Elapsed wall time since the script started, as h:mm:ss."""
    return str(timedelta(seconds=int(time.time() - _T0)))


# ---------------------------------------------------------------- dataset

def pair_lengths(df: pd.DataFrame, tokenizer, chunk: int = 50_000) -> pd.Series:
    """Token length of each seq1/seq2 pair. Batched."""
    out = []
    for start in range(0, len(df), chunk):
        block = df.iloc[start:start + chunk]
        enc = tokenizer(block["seq1"].tolist(), block["seq2"].tolist())
        out.extend(len(ids) for ids in enc["input_ids"])
    return pd.Series(out, index=df.index)


def filter_by_length(df: pd.DataFrame, tokenizer, max_length: int) -> pd.DataFrame:
    """Drop pairs that exceed max_length tokens once special tokens are added."""
    keep = pair_lengths(df, tokenizer) <= max_length
    dropped = int((~keep).sum())
    print(f"Length filter: dropping {dropped}/{len(df)} pairs over {max_length} tokens "
          f"({dropped / len(df):.1%})", flush=True)
    return df[keep].reset_index(drop=True)


class RnaPairDataset(Dataset):
    """A seq1/seq2/label CSV, tokenized per item. Padding happens per batch in the collate fn."""

    def __init__(self, df: pd.DataFrame, tokenizer, max_length: int = 512):
        self.df = df
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        encoding = self.tokenizer(row["seq1"], row["seq2"],
                                  truncation=True, max_length=self.max_length)
        encoding["labels"] = int(row["label"])
        return encoding


def make_collate_fn(tokenizer):
    """Pad each batch to its own longest sequence rather than to a fixed max_length."""
    def collate_fn(batch):
        labels = [item.pop("labels") for item in batch]
        padded = tokenizer.pad(batch, return_tensors="pt")
        padded["labels"] = torch.tensor(labels)
        return padded
    return collate_fn


def load_csv(path: Path, tokenizer, max_length: int, max_rows: int | None,
             seed: int, name: str) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    print(f"{name}: {len(df)} rows from {path}", flush=True)

    # Sample a pool BEFORE the length filter. Filtering first would mean tokenizing
    # every row in the file just to keep a few hundred of them. The pool is 3x the
    # target so there are still enough rows left after the filter drops the long ones.
    if max_rows is not None and max_rows < len(df):
        pool = min(len(df), max_rows * 3)
        df = df.sample(n=pool, random_state=seed).reset_index(drop=True)
        print(f"{name}: sampled a pool of {pool} rows before filtering (seed {seed})", flush=True)

    df = filter_by_length(df, tokenizer, max_length)

    # Subsetting is a property of the run, not the dataset: fixed seed, test set untouched.
    if max_rows is not None:
        if max_rows < len(df):
            df = df.sample(n=max_rows, random_state=seed).reset_index(drop=True)
        print(f"{name}: using {len(df)} rows (requested at most {max_rows})", flush=True)
    return df


# ---------------------------------------------------------------- evaluation

def _eval_pass(model, loader, device) -> tuple[list[int], list[float]]:
    model.eval()
    all_labels, all_probs = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**batch).logits
            probs = torch.softmax(logits, dim=-1)[:, 1]
            all_labels.extend(labels.tolist())
            all_probs.extend(probs.cpu().tolist())
    return all_labels, all_probs


def evaluate(model, dataset, collate_fn, batch_size, device
             ) -> tuple[float, float, list[int], list[float], int]:
    """Evaluate, halving the batch size and retrying if the GPU runs out of memory.
    """
    bs = batch_size
    while True:
        try:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            loader = DataLoader(dataset, batch_size=bs, collate_fn=collate_fn)
            all_labels, all_probs = _eval_pass(model, loader, device)
            break
        except torch.cuda.OutOfMemoryError:
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print(f"  eval OOM, retrying at batch {bs}", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()

    preds = [1 if p >= 0.5 else 0 for p in all_probs]
    acc = accuracy_score(all_labels, preds)
    auc = roc_auc_score(all_labels, all_probs) if len(set(all_labels)) > 1 else float("nan")
    return acc, auc, all_labels, all_probs, bs


# ---------------------------------------------------------------- training

def fine_tune(train_csv: Path, test_csv: Path, output_dir: Path, epochs: int = 3,
              batch_size: int = 16, lr: float = 2e-5, max_length: int = 512,
              max_train: int | None = None, max_test: int | None = None,
              seed: int = 42, overwrite: bool = False,
              eval_batch_size: int | None = None, eval_every: int = 1):
    if output_dir.exists() and any(output_dir.iterdir()) and not overwrite:
        raise SystemExit(f"ERROR: {output_dir} already exists and is not empty. "
                         f"Pick another --output_dir or pass --overwrite.")
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    tokenizer = RnaTokenizer.from_pretrained(MODEL_NAME)
    model = RnaErnieForSequencePrediction.from_pretrained(MODEL_NAME, num_labels=2).to(device)

    model.sequence_head.criterion.problem_type = "multiclass"

    train_df = load_csv(train_csv, tokenizer, max_length, max_train, seed, "train")
    test_df = load_csv(test_csv, tokenizer, max_length, max_test, seed, "test")

    collate_fn = make_collate_fn(tokenizer)
    train_loader = DataLoader(RnaPairDataset(train_df, tokenizer, max_length),
                              batch_size=batch_size, shuffle=True, collate_fn=collate_fn)

    eval_bs = eval_batch_size if eval_batch_size is not None else batch_size * 2
    test_ds = RnaPairDataset(test_df, tokenizer, max_length)
    print(f"train batch {batch_size}, eval batch {eval_bs}, "
          f"{len(train_loader)} train steps/epoch, "
          f"{-(-len(test_ds) // eval_bs)} eval steps/pass", flush=True)

    optimizer = AdamW(model.parameters(), lr=lr)
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)

        if epoch < epochs and epoch % eval_every == 0:
            acc, auc, _, _, eval_bs = evaluate(model, test_ds, collate_fn, eval_bs, device)
            print(f"Epoch {epoch}/{epochs}  train_loss={avg_loss:.4f}  "
                  f"test_acc={acc:.3f}  test_auc={auc:.3f}  ({SECONDS_fmt()})", flush=True)
            history.append({"epoch": epoch, "train_loss": avg_loss,
                            "test_acc": acc, "test_auc": auc})
        else:
            print(f"Epoch {epoch}/{epochs}  train_loss={avg_loss:.4f}  "
                  f"(eval skipped)  ({SECONDS_fmt()})", flush=True)
            history.append({"epoch": epoch, "train_loss": avg_loss,
                            "test_acc": None, "test_auc": None})

    # ---- saves the weights FIRST.
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Weights saved to {output_dir} ({SECONDS_fmt()})", flush=True)

    # ---- final evaluation
    acc, auc, labels, probs, eval_bs = evaluate(model, test_ds, collate_fn, eval_bs, device)
    print(f"FINAL  test_acc={acc:.3f}  test_auc={auc:.3f}  ({SECONDS_fmt()})", flush=True)
    history[-1]["test_acc"] = acc
    history[-1]["test_auc"] = auc

    pd.DataFrame({"label": labels, "prob": probs}).to_csv(
        output_dir / "test_predictions.csv", index=False)
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    with open(output_dir / "run_config.json", "w") as f:
        json.dump({"train_csv": str(train_csv), "test_csv": str(test_csv),
                   "epochs": epochs, "batch_size": batch_size, "lr": lr,
                   "max_length": max_length, "max_train": max_train,
                   "max_test": max_test, "seed": seed,
                   "eval_batch_size": eval_bs, "eval_every": eval_every,
                   "wall_time": SECONDS_fmt(),
                   "n_train": len(train_df), "n_test": len(test_df),
                   "device": device.type}, f, indent=2)

    print(f"\nSaved model, test_predictions.csv, history.csv and run_config.json to {output_dir}")
    return model


def main():
    p = argparse.ArgumentParser(description="Fine-tune RNAErnie on RNA pair classification")
    p.add_argument("train_csv", type=Path, help="Training CSV with seq1, seq2, label")
    p.add_argument("test_csv", type=Path, help="Test CSV with seq1, seq2, label")
    p.add_argument("--output_dir", type=Path, default=Path("models/rnaernie_run"),
                   help="Where to save the model and metrics (default: models/rnaernie_run)")
    p.add_argument("--epochs", type=int, default=3, help="Epochs (default: 3)")
    p.add_argument("--batch_size", type=int, default=16, help="Batch size (default: 16)")
    p.add_argument("--lr", type=float, default=2e-5, help="Learning rate (default: 2e-5)")
    p.add_argument("--max_length", type=int, default=512, help="Token cap (default: 512)")
    p.add_argument("--max_train", type=int, default=None,
                   help="Randomly subsample the training set to N rows (test set unchanged)")
    p.add_argument("--max_test", type=int, default=None,
                   help="Subsample the TEST set too. Smoke tests only -- this changes the "
                        "test set, so results are not comparable across runs")
    p.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    p.add_argument("--overwrite", action="store_true",
                   help="Allow writing into a non-empty --output_dir")
    p.add_argument("--eval_batch_size", type=int, default=None,
                   help="Batch size for evaluation (default: 4x --batch_size)")
    p.add_argument("--eval_every", type=int, default=1,
                   help="Evaluate every N epochs. The last epoch is always evaluated "
                        "(default: 1, i.e. every epoch)")
    args = p.parse_args()

    fine_tune(args.train_csv, args.test_csv, args.output_dir, args.epochs, args.batch_size,
              args.lr, args.max_length, args.max_train, args.max_test, args.seed,
              args.overwrite, args.eval_batch_size, args.eval_every)


if __name__ == "__main__":
    main()