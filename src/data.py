"""Loading, validating, cleaning, and chronologically splitting transaction data."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

REQUIRED_COLUMNS = [
    "step", "type", "amount",
    "nameOrig", "oldbalanceOrg", "newbalanceOrig",
    "nameDest", "oldbalanceDest", "newbalanceDest",
]
NUMERIC_COLUMNS = [
    "step", "amount",
    "oldbalanceOrg", "newbalanceOrig",
    "oldbalanceDest", "newbalanceDest",
]
TEXT_COLUMNS = ["type", "nameOrig", "nameDest"]
LABEL_COLUMN = "isFraud"
OPTIONAL_EXCLUDED_COLUMNS = ["isFlaggedFraud"]


def validate_schema(df: pd.DataFrame, require_label: bool = True) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if require_label and LABEL_COLUMN not in df.columns:
        missing.append(LABEL_COLUMN)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")


def compute_file_sha256(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a dataset file in streaming chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def clean_transactions(
    df: pd.DataFrame,
    require_label: bool = True,
    drop_invalid: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Validate schema/types, handle missing/invalid values, and sort stably by `step`."""
    validate_schema(df, require_label=require_label)
    raw_rows = int(len(df))
    if raw_rows == 0:
        raise ValueError("Dataset contains zero rows.")

    cleaned = df.copy()
    valid_mask = pd.Series(True, index=cleaned.index)

    for col in TEXT_COLUMNS:
        non_null = cleaned[col].notna()
        stripped = cleaned[col].where(non_null, "").astype(str).str.strip()
        valid_mask &= non_null & (stripped != "")
        cleaned[col] = stripped

    for col in NUMERIC_COLUMNS:
        numeric = pd.to_numeric(cleaned[col], errors="coerce")
        finite = np.isfinite(numeric.fillna(np.nan).to_numpy(dtype=float))
        valid_mask &= numeric.notna() & pd.Series(finite, index=cleaned.index)
        if col in ("step", "amount"):
            valid_mask &= numeric >= 0
        cleaned[col] = numeric

    if require_label or LABEL_COLUMN in cleaned.columns:
        labels = pd.to_numeric(cleaned[LABEL_COLUMN], errors="coerce")
        valid_labels = labels.notna() & labels.isin([0, 1])
        if require_label:
            valid_mask &= valid_labels
        cleaned[LABEL_COLUMN] = labels

    invalid_count = int((~valid_mask).sum())
    if invalid_count > 0 and not drop_invalid:
        raise ValueError(f"Dataset contains {invalid_count} invalid or missing row(s).")

    cleaned = cleaned.loc[valid_mask].copy()
    if cleaned.empty:
        raise ValueError("No valid transaction rows remain after cleaning missing/invalid values.")

    cleaned["step"] = cleaned["step"].astype(np.int64)
    if LABEL_COLUMN in cleaned.columns and cleaned[LABEL_COLUMN].notna().all():
        cleaned[LABEL_COLUMN] = cleaned[LABEL_COLUMN].astype(np.int64)

    cleaned = cleaned.sort_values("step", kind="stable").reset_index(drop=True)
    stats = {
        "raw_rows": raw_rows,
        "valid_rows": int(len(cleaned)),
        "dropped_invalid_rows": invalid_count,
    }
    return cleaned, stats


def load_transactions_with_stats(
    path: str | Path | None = None,
    require_label: bool = True,
    drop_invalid: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Read, validate, clean, and time-sort a PaySim-format CSV with row stats."""
    path = Path(path) if path else config.RAW_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Place the official Kaggle PaySim CSV at {config.RAW_PATH} "
            "(do not substitute synthetic sample data for real model training)."
        )
    df = pd.read_csv(path, low_memory=False)
    cleaned, stats = clean_transactions(
        df, require_label=require_label, drop_invalid=drop_invalid
    )
    stats["dataset_path"] = str(path.resolve())
    stats["dataset_filename"] = path.name
    return cleaned, stats


def load_transactions(path: str | Path | None = None, require_label: bool = True) -> pd.DataFrame:
    """Read a PaySim-format CSV, clean invalid rows, and return it sorted by time."""
    df, _ = load_transactions_with_stats(path=path, require_label=require_label, drop_invalid=True)
    return df


def time_split(
    df: pd.DataFrame,
    train_frac: float = config.TRAIN_FRAC,
    val_frac: float = config.VAL_FRAC,
):
    """Split by time so the model never trains on the future.

    Cut points are step quantiles, so every hour lands wholly in one split.
    """
    t_train = df["step"].quantile(train_frac)
    t_val = df["step"].quantile(train_frac + val_frac)
    train = df[df["step"] <= t_train]
    val = df[(df["step"] > t_train) & (df["step"] <= t_val)]
    test = df[df["step"] > t_val]
    return train, val, test
