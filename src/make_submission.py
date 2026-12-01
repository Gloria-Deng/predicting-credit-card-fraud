"""Combine test-set predictions by averaging their percentile ranks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/submission.csv"))
    parser.add_argument("predictions", type=Path, nargs="+")
    args = parser.parse_args()

    sample = pd.read_csv(args.data / "sample_submission.csv", usecols=["id"])
    test = pd.read_csv(args.data / "test.csv", usecols=["id"])
    ranks = pd.DataFrame({
        str(path): np.load(path, allow_pickle=False) for path in args.predictions
    }, index=test["id"]).rank(pct=True)
    scores = ranks.mean(axis=1)
    submission = sample.assign(is_fraud=scores.loc[sample["id"]].to_numpy())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
