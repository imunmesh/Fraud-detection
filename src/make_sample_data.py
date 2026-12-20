"""Generate a small PaySim-shaped synthetic dataset so the pipeline runs without Kaggle.

The numbers are made up: use this only to check that the code works.
Real results need the real PaySim file.

Usage:
    python -m src.make_sample_data --rows 200000
"""
import argparse

import numpy as np
import pandas as pd

from . import config


def make_sample(n_rows: int = 200_000, fraud_rate: float = 0.006, seed: int = config.SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = np.sort(rng.integers(1, 744, n_rows))
    types = rng.choice(
        ["PAYMENT", "CASH_IN", "CASH_OUT", "TRANSFER", "DEBIT"],
        size=n_rows, p=[0.34, 0.22, 0.35, 0.08, 0.01],
    )
    old_orig = rng.gamma(1.2, 60_000, n_rows) * (rng.random(n_rows) > 0.3)
    amount = np.minimum(rng.lognormal(10.5, 1.2, n_rows), np.where(old_orig > 0, old_orig, 1e6))

    is_fraud = np.zeros(n_rows, dtype=int)
    risky = np.isin(types, ["TRANSFER", "CASH_OUT"])
    is_fraud[risky & (rng.random(n_rows) < fraud_rate / 0.43)] = 1

    # Fraud pattern: large amounts that drain the sender's account, often at night.
    f = is_fraud == 1
    old_orig[f] = rng.lognormal(12.5, 0.8, f.sum())
    amount[f] = old_orig[f]
    steps[f] = np.where(rng.random(f.sum()) < 0.5, (steps[f] // 24) * 24 + rng.integers(0, 6, f.sum()), steps[f])
    steps = np.clip(steps, 1, 743)

    new_orig = np.where(f, 0.0, np.maximum(old_orig - amount, 0.0))
    old_dest = np.where(rng.random(n_rows) < 0.4, 0.0, rng.gamma(1.0, 150_000, n_rows))
    new_dest = np.where(types == "PAYMENT", 0.0, old_dest + amount)
    new_dest = np.where(f & (types == "CASH_OUT") & (rng.random(n_rows) < 0.5), old_dest, new_dest)

    dest_prefix = np.where(types == "PAYMENT", "M", "C")
    df = pd.DataFrame({
        "step": steps,
        "type": types,
        "amount": amount.round(2),
        "nameOrig": ["C" + str(i) for i in rng.integers(1e8, 2e9, n_rows)],
        "oldbalanceOrg": old_orig.round(2),
        "newbalanceOrig": new_orig.round(2),
        "nameDest": [p + str(i) for p, i in zip(dest_prefix, rng.integers(1e8, 1.2e8, n_rows))],
        "oldbalanceDest": old_dest.round(2),
        "newbalanceDest": new_dest.round(2),
        "isFraud": is_fraud,
        "isFlaggedFraud": 0,
    })
    return df.sort_values("step", kind="stable").reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--out", default=str(config.SAMPLE_PATH))
    args = parser.parse_args()
    df = make_sample(args.rows)
    config.SAMPLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df):,} rows ({int(df.isFraud.sum())} fraud) to {args.out}")
