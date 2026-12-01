"""Audit sequential ID autocorrelation, periodic signals, and forward AUC drift."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("outputs/id_signal_audit.json"))
    args = parser.parse_args()

    train = pd.read_csv(args.data_dir / "train.csv", usecols=["id", "is_fraud"])
    ids = train["id"].to_numpy(dtype=np.int64)
    y = train["is_fraud"].to_numpy(dtype=np.int8)
    report = {"n": int(len(y)), "fraud_rate": float(y.mean()), "id_range": [int(ids.min()), int(ids.max())]}
    report["point_biserial"] = float(np.corrcoef(ids, y)[0, 1])
    report["spearman"] = float(spearmanr(ids, y).statistic)

    bins = np.array_split(np.arange(len(y)), 50)
    rates = np.array([y[b].mean() for b in bins])
    report["bin50_min"] = float(rates.min())
    report["bin50_max"] = float(rates.max())
    report["bin50_std"] = float(rates.std())

    centered = y.astype(np.float64) - y.mean()
    lags = [1, 2, 5, 10, 50, 100, 1000, 10000, 50000]
    denom = float(np.dot(centered, centered)) or 1.0
    report["autocorrelation"] = {
        str(lag): float(np.dot(centered[:-lag], centered[lag:]) / denom)
        for lag in lags if lag < len(centered)
    }

    freq, power = signal.periodogram(centered)
    report["fft_top"] = [
        {"period": float(1.0 / freq[j]) if freq[j] else float("inf"), "power": float(power[j])}
        for j in (np.argsort(power[1:])[-10:][::-1] + 1)
    ]

    report["forward"] = []
    for cut, end in [(350000, 500000), (500000, 600000), (600000, 700000)]:
        tr = ids <= cut
        va = (ids > cut) & (ids <= end)
        if not tr.any() or not va.any():
            continue
        x = ids.astype(np.float64)[:, None]
        for name, model in {
            "linear": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=200)),
            "spline8": make_pipeline(SplineTransformer(n_knots=8, degree=3), StandardScaler(), LogisticRegression(C=1.0, max_iter=200)),
        }.items():
            model.fit(x[tr], y[tr])
            pred = model.predict_proba(x[va])[:, 1]
            report["forward"].append({"train_end": cut, "valid_end": end, "model": name, "auc": float(roc_auc_score(y[va], pred))})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
