"""Regenerate the main results table and figure with one command, and check them.

    python reproduce.py            # test split, all models except kNN (about 5 min on a laptop CPU)
    python reproduce.py --knn      # also LaBSE + kNN (slow without the embeddings/ cache: encodes
                                   # about 48,000 sentences with LaBSE)
    python reproduce.py --valid    # same on the validation split (checks against final_valid.csv)

The models are fitted on train with the hyperparameters selected on validation (read from the
committed tuning CSVs) and evaluated by scripts/final_test.py. Outputs go to results/reproduced/,
so the committed results are never overwritten; the new table is then compared with the committed
one (results/final_test.csv or results/final_valid.csv), model by model.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
OUT = RESULTS / "reproduced"
TOLERANCE = 0.001  # largest macro-F1 difference still counted as a match (rounding to 3 decimals)


def compare(split):
    committed = pd.read_csv(RESULTS / f"final_{split}.csv")
    new = pd.read_csv(OUT / f"final_{split}.csv")
    both = committed.merge(new, on=["task", "model"], suffixes=("_committed", "_new"))
    both["difference"] = (both["macro_f1_new"] - both["macro_f1_committed"]).abs()
    both["match"] = both["difference"] <= TOLERANCE
    cols = ["task", "model", "macro_f1_committed", "macro_f1_new", "difference", "match"]
    print("\n" + both[cols].round(3).to_string(index=False))
    if both["match"].all():
        print(f"\nMATCH: all {len(both)} macro-F1 values agree with results/final_{split}.csv "
              f"(within {TOLERANCE}).")
    else:
        print(f"\nMISMATCH in {(~both['match']).sum()} row(s); see the table above.")
    return both["match"].all()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--knn", action="store_true", help="include LaBSE + kNN (slow without cache)")
    parser.add_argument("--valid", action="store_true", help="use the validation split instead of test")
    args = parser.parse_args()

    split = "valid" if args.valid else "test"
    cmd = [sys.executable, str(ROOT / "scripts" / "final_test.py"), "--out-dir", str(OUT)]
    cmd += [] if args.valid else ["--final"]
    cmd += ["--knn"] if args.knn else []
    print("Running:", " ".join(cmd), "\n", flush=True)
    subprocess.run(cmd, check=True)

    print(f"\nRegenerated: results/reproduced/final_{split}.csv (main table) and "
          f"results/reproduced/final_{split}.png (main figure)")
    if (RESULTS / f"final_{split}.csv").exists():
        sys.exit(0 if compare(split) else 1)
    print(f"No committed results/final_{split}.csv to compare with.")


if __name__ == "__main__":
    main()
