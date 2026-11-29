"""Regenerate the main results table and figure with one command, and check them.

    python reproduce.py          # about 5 min on a laptop CPU
    python reproduce.py --knn    # also LaBSE + kNN on validation (slow without the embeddings/
                                 # cache: encodes about 56,000 train and validation sentences with LaBSE)

Two steps, both written to results/reproduced/ (nothing committed in results/ is overwritten):

1. Validation: every model is fitted again on train, with the hyperparameters read from the
   committed tuning CSVs, and scored on the validation split (compared with final_valid.csv).
2. Test (main table): the test split is locked and was used once. The test table, confidence
   intervals and figure are recomputed from the committed per-sentence test predictions
   (results/final_test_predictions_*.csv); no model is fitted or applied to the test sentences
   again (compared with final_test.csv).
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


def run(extra):
    cmd = [sys.executable, str(ROOT / "scripts" / "final_test.py"), "--out-dir", str(OUT)] + extra
    print("Running:", " ".join(cmd), "\n", flush=True)
    subprocess.run(cmd, check=True)


def compare(split):
    committed = pd.read_csv(RESULTS / f"final_{split}.csv")
    new = pd.read_csv(OUT / f"final_{split}.csv")
    both = committed.merge(new, on=["task", "model"], suffixes=("_committed", "_new"))
    both["difference"] = (both["macro_f1_new"] - both["macro_f1_committed"]).abs()
    both["match"] = both["difference"] <= TOLERANCE
    cols = ["task", "model", "macro_f1_committed", "macro_f1_new", "difference", "match"]
    print("\n" + both[cols].round(3).to_string(index=False))
    ok = both["match"].all() and len(both) == len(committed)
    if ok:
        print(f"\nMATCH: all {len(both)} macro-F1 values agree with results/final_{split}.csv "
              f"(within {TOLERANCE}).\n")
    else:
        print(f"\nMISMATCH with results/final_{split}.csv; see the table above.\n")
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--knn", action="store_true", help="include LaBSE + kNN on validation")
    args = parser.parse_args()

    run(["--knn"] if args.knn else [])  # 1. validation: refit and score
    ok = compare("valid")

    if (RESULTS / "final_test_predictions_sentiment.csv").exists():
        run(["--final", "--rescore"])  # 2. test: rescore committed predictions, no refitting
        ok = compare("test") and ok
    else:
        print("No committed test predictions yet (results/final_test_predictions_*.csv).")

    print("Regenerated tables and figures are in results/reproduced/ (final_valid*, final_test*).")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
