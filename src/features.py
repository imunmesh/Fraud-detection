"""Feature engineering for post-transaction fraud DETECTION (investigation and monitoring).

Scope: features are computed after a transaction has completed. They include the
post-transaction balances (newbalanceOrig, newbalanceDest) and the balance-mismatch
features derived from them. These are very strong signals in PaySim, but they are NOT
available before a payment is authorised, so this is not a pre-transaction fraud
PREVENTION model. For real-time blocking, drop those columns and retrain.

History features only count transactions from strictly earlier `step`s. Rows that share
a step have no reliable chronological order, so they are never used as history for each
other. `build_features` expects `df` sorted by `step` (load_transactions does this).
For a live application, keep transaction history in a database and compute history
features from it instead of relying on CSV row order.

PaySim's `step` is a simulation hour (1 step = 1 simulated hour), not a verified
real-world clock time, so `hour_of_day` and `is_night` are simulation-hour buckets.
"""
import numpy as np
import pandas as pd

TX_TYPES = ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]

FEATURE_COLUMNS = [
    "amount", "log_amount",
    "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
    "error_balance_orig", "error_balance_dest",
    "amount_to_balance_orig", "orig_emptied", "dest_was_empty",
    "hour_of_day", "is_night",
    "dest_prior_txn_count", "dest_is_merchant",
] + [f"type_{t}" for t in TX_TYPES]


def build_features(
    df: pd.DataFrame,
    prior_dest_counts: pd.Series | np.ndarray | None = None,
) -> pd.DataFrame:
    """Build post-transaction feature matrix.

    When `prior_dest_counts` is supplied (e.g., from PostgreSQL history across prior
    uploads for strictly earlier `step`s), it is added to the within-frame strictly
    earlier destination count so cross-upload history is preserved without future or
    same-step leakage.
    """
    if not df["step"].is_monotonic_increasing:
        raise ValueError("build_features needs rows sorted by `step`; use data.load_transactions.")
    out = pd.DataFrame(index=df.index)

    out["amount"] = df["amount"]
    out["log_amount"] = np.log1p(df["amount"])
    for col in ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]:
        out[col] = df[col]

    # Accounting mismatches: in clean transactions these are ~0.
    out["error_balance_orig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
    out["error_balance_dest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]

    # How much of the sender's balance is moved, and whether it is drained.
    out["amount_to_balance_orig"] = df["amount"] / (df["oldbalanceOrg"] + 1.0)
    out["orig_emptied"] = ((df["newbalanceOrig"] == 0) & (df["oldbalanceOrg"] > 0)).astype(int)
    out["dest_was_empty"] = (df["oldbalanceDest"] == 0).astype(int)

    # Simulation-hour bucket (step mod 24), not a verified real-world clock hour.
    out["hour_of_day"] = df["step"] % 24
    out["is_night"] = out["hour_of_day"].isin(range(0, 6)).astype(int)

    # History signal: transactions to this destination in strictly EARLIER steps.
    # cumcount over the destination counts all earlier rows (same step included);
    # subtracting the cumcount within (destination, step) removes the same-step rows.
    within_prior = (
        df.groupby("nameDest").cumcount() - df.groupby(["nameDest", "step"]).cumcount()
    )
    if prior_dest_counts is not None:
        ext = np.asarray(prior_dest_counts, dtype=np.int64)
        if len(ext) != len(df):
            raise ValueError("prior_dest_counts must match df length.")
        if (ext < 0).any():
            raise ValueError("prior_dest_counts must be non-negative.")
        within_prior = within_prior + ext
    out["dest_prior_txn_count"] = within_prior
    out["dest_is_merchant"] = df["nameDest"].astype(str).str.startswith("M").astype(int)

    for t in TX_TYPES:
        out[f"type_{t}"] = (df["type"] == t).astype(int)

    return out[FEATURE_COLUMNS]
