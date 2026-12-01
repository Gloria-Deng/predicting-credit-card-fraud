"""Apply the low-risk ranking adjustment to an existing fraud submission."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import rankdata


TARGET = "is_fraud"
FLAGS = [
    "cvv_retry_count", "prior_disputes", "is_new_merchant", "is_foreign_transaction",
    "used_vpn", "ip_country_mismatch", "billing_shipping_mismatch", "is_ai_generated_scam_attempt",
]


def rank_logit(values):
    values = np.asarray(values, dtype=np.float64)
    return logit(np.clip((rankdata(values) - 0.5) / len(values), 1e-6, 1 - 1e-6))


def uniform_rank(values):
    return (rankdata(np.asarray(values, dtype=np.float64)) - 0.5) / len(values)


def clean_mask(frame):
    return (~frame[FLAGS].fillna(False).to_numpy(dtype=bool).any(axis=1)
            & frame['cvv_retry_count'].eq(0).to_numpy()
            & frame['prior_disputes'].eq(0).to_numpy())


def original_zones(frame):
    r = frame['merchant_risk_score'].to_numpy()
    v = frame['velocity_score'].to_numpy()
    clean = clean_mask(frame)
    return ((r < 13.1) | ((v <= 4.1) & (r <= 20.0))
            | (clean & (((v <= 4.1) & (r <= 33.8)) | ((v <= 6.0) & (r <= 25.0)))))


def expanded_zones(frame):
    r = frame['merchant_risk_score'].to_numpy()
    v = frame['velocity_score'].to_numpy()
    clean = clean_mask(frame)
    z_all = ((r < 13.1) | ((v <= 4.1) & (r <= 21.5))
             | ((v <= 5.8) & (r <= 20.1)) | ((v <= 10.0) & (r <= 13.6)))
    z_clean = clean & (((v <= 4.1) & (r <= 34.6))
                       | ((v <= 6.0) & (r <= 25.3))
                       | ((v <= 10.0) & (r <= 16.8)))
    return z_all | z_clean


def extension_mask(frame, exempt):
    velocity = frame['velocity_score'].to_numpy()
    merchant = frame['merchant_risk_score'].to_numpy()
    clean = clean_mask(frame)
    return ((~exempt & (merchant <= 20) & (velocity <= 5.8))
            | (~exempt & clean & (velocity <= 4.1) & (merchant <= 34.3)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/adjusted_submission.csv"))
    args = parser.parse_args()

    test = pd.read_csv(args.data / "test.csv")
    sample = pd.read_csv(args.data / "sample_submission.csv", usecols=["id"])
    scores = pd.read_csv(args.reference).set_index("id")[TARGET]
    reference = rank_logit(scores.loc[test["id"]].to_numpy())

    risk = test["merchant_risk_score"].to_numpy()
    velocity = test["velocity_score"].to_numpy()
    original = original_zones(test)
    known = original | extension_mask(test, original) | (clean_mask(test) & (risk + 2.5 * velocity < 34.5))
    incremental = expanded_zones(test) & ~known
    reference[incremental] -= 20.0
    adjusted = pd.Series(uniform_rank(reference), index=test["id"])

    submission = sample.assign(is_fraud=adjusted.loc[sample["id"]].to_numpy())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False, float_format="%.11g")
    print(f"Adjusted {incremental.sum():,} transactions")


if __name__ == "__main__":
    main()
