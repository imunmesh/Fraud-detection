"""Train XGBoost, Random Forest and Isolation Forest, then evaluate on a held-out future period.

Usage:
    python -m src.train                              # uses data/raw/paysim.csv
    python -m src.train --data path/to/paysim.csv
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from . import config
from .data import (
    LABEL_COLUMN,
    OPTIONAL_EXCLUDED_COLUMNS,
    compute_file_sha256,
    load_transactions_with_stats,
    time_split,
)
from .evaluate import best_f1_threshold, build_comparison_report, full_report
from .features import FEATURE_COLUMNS, build_features
from .models import IsolationScorer, ensemble_score, make_rf, make_xgb


def downsample_negatives(X, y, max_neg: int, seed: int):
    """Keep all fraud rows and at most `max_neg` legit rows (train split only)."""
    neg_idx = y.index[y == 0]
    if len(neg_idx) <= max_neg:
        return X, y
    keep_neg = pd.Series(neg_idx).sample(max_neg, random_state=seed)
    keep = y.index[y == 1].union(pd.Index(keep_neg))
    return X.loc[keep], y.loc[keep]


def infer_dataset_source(data_path: Path, explicit_source: str | None = None) -> str:
    if explicit_source:
        return explicit_source
    if data_path.name == config.SAMPLE_PATH.name:
        return "synthetic_sample"
    return "official_kaggle_paysim"


def _split_class_stats(y: pd.Series) -> dict:
    total = int(len(y))
    fraud = int(y.sum())
    legit = total - fraud
    return {
        "rows": total,
        "fraud": fraud,
        "legitimate": legit,
        "fraud_rate": float(fraud / total) if total else 0.0,
    }


def train_pipeline(
    data_path: str | Path | None = None,
    model_dir: str | Path | None = None,
    report_dir: str | Path | None = None,
    dataset_source: str | None = None,
) -> dict:
    """Train, tune, evaluate, and save models + full provenance & comparison reports."""
    resolved_data = Path(data_path) if data_path else config.RAW_PATH
    resolved_model_dir = Path(model_dir) if model_dir else config.MODEL_DIR
    resolved_report_dir = Path(report_dir) if report_dir else config.REPORT_DIR

    df, load_stats = load_transactions_with_stats(resolved_data, require_label=True, drop_invalid=True)
    dataset_hash = compute_file_sha256(resolved_data)
    source_label = infer_dataset_source(resolved_data, dataset_source)
    print(
        f"Loaded {len(df):,} valid rows from {resolved_data} "
        f"(dropped {load_stats['dropped_invalid_rows']:,} invalid), "
        f"fraud rate {df[LABEL_COLUMN].mean():.4%}"
    )

    for excluded in (LABEL_COLUMN, *OPTIONAL_EXCLUDED_COLUMNS):
        if excluded in FEATURE_COLUMNS:
            raise RuntimeError(f"Forbidden column '{excluded}' found in FEATURE_COLUMNS.")

    # Features first (backward-looking `step` history only), then split chronologically.
    X_all = build_features(df)
    y_all = df[LABEL_COLUMN]
    train, val, test = time_split(df)
    if train.empty or val.empty or test.empty:
        raise ValueError("One or more chronological splits are empty; check dataset size or step distribution.")
    if not (train["step"].max() < val["step"].min() and val["step"].max() < test["step"].min()):
        raise RuntimeError("Chronological split boundary overlap detected.")

    X_tr, y_tr = X_all.loc[train.index], y_all.loc[train.index]
    X_va, y_va = X_all.loc[val.index], y_all.loc[val.index]
    X_te, y_te = X_all.loc[test.index], y_all.loc[test.index]
    print(f"Split -> train {len(X_tr):,} | val {len(X_va):,} | test {len(X_te):,}")
    print(f"Fraud  -> train {int(y_tr.sum())} | val {int(y_va.sum())} | test {int(y_te.sum())}")
    if min(y_tr.sum(), y_va.sum(), y_te.sum()) == 0:
        raise SystemExit("A split has zero fraud cases; check your data or split fractions.")

    X_fit, y_fit = downsample_negatives(X_tr, y_tr, config.MAX_TRAIN_NEGATIVES, config.SEED)
    pos_weight = float((y_fit == 0).sum() / max((y_fit == 1).sum(), 1))

    print("Training XGBoost...")
    xgb = make_xgb(pos_weight).fit(X_fit, y_fit)
    print("Training Random Forest...")
    rf = make_rf().fit(X_fit, y_fit)
    print("Training Isolation Forest (unsupervised, no labels)...")
    iso = IsolationScorer().fit(X_tr)

    def score_all(X):
        s = {
            "xgb": xgb.predict_proba(X)[:, 1],
            "rf": rf.predict_proba(X)[:, 1],
            "iso": iso.score(X),
        }
        s["ensemble"] = ensemble_score(s["xgb"], s["rf"], s["iso"])
        return s

    val_scores, test_scores = score_all(X_va), score_all(X_te)

    results = {}
    for name in ["xgb", "rf", "iso", "ensemble"]:
        thr = best_f1_threshold(y_va, val_scores[name])  # tuned on validation only
        results[name] = full_report(y_te, test_scores[name], thr)  # reported on test

    table = pd.DataFrame(results).T[["pr_auc", "roc_auc", "precision", "recall", "f1", "threshold"]]
    print("\nTest-set results (threshold tuned on validation):")
    print(table.round(4).to_string())

    trained_at = datetime.now(timezone.utc).isoformat()
    provenance = {
        "trained_at": trained_at,
        "dataset_source": source_label,
        "dataset_filename": resolved_data.name,
        "dataset_row_count": int(len(df)),
        "raw_row_count": int(load_stats["raw_rows"]),
        "dropped_invalid_rows": int(load_stats["dropped_invalid_rows"]),
        "dataset_sha256": dataset_hash,
        "class_distribution": {
            "total": _split_class_stats(y_all),
            "train": _split_class_stats(y_tr),
            "validation": _split_class_stats(y_va),
            "test": _split_class_stats(y_te),
            "train_fit_after_downsampling": _split_class_stats(y_fit),
        },
        "splits": {
            "train_frac": config.TRAIN_FRAC,
            "val_frac": config.VAL_FRAC,
            "test_frac": round(1.0 - config.TRAIN_FRAC - config.VAL_FRAC, 4),
            "train": {"rows": int(len(train)), "step_min": int(train["step"].min()), "step_max": int(train["step"].max())},
            "validation": {"rows": int(len(val)), "step_min": int(val["step"].min()), "step_max": int(val["step"].max())},
            "test": {"rows": int(len(test)), "step_min": int(test["step"].min()), "step_max": int(test["step"].max())},
        },
        "feature_columns": list(FEATURE_COLUMNS),
        "excluded_columns": [LABEL_COLUMN, *OPTIONAL_EXCLUDED_COLUMNS],
        "model_versions": {
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "model_config": {
            "seed": config.SEED,
            "max_train_negatives": config.MAX_TRAIN_NEGATIVES,
            "ensemble_weights": dict(config.ENSEMBLE_WEIGHTS),
            "xgb_scale_pos_weight": pos_weight,
            "xgb_params": xgb.get_params(),
            "rf_params": rf.get_params(),
            "iso_params": iso.model.get_params(),
            "iso_scaling_bounds": {"lo": float(iso.lo_), "hi": float(iso.hi_)},
        },
    }

    resolved_model_dir.mkdir(parents=True, exist_ok=True)
    resolved_report_dir.mkdir(parents=True, exist_ok=True)

    artifact_path = resolved_model_dir / "fraud_models.joblib"
    joblib.dump(
        {
            "xgb": xgb,
            "rf": rf,
            "iso": iso,
            "features": FEATURE_COLUMNS,
            "thresholds": {k: v["threshold"] for k, v in results.items()},
            "metadata": provenance,
        },
        artifact_path,
    )
    (resolved_model_dir / "fraud_models.metadata.json").write_text(
        json.dumps(provenance, indent=2, default=str), encoding="utf-8"
    )

    (resolved_report_dir / "metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    (resolved_report_dir / "training_summary.json").write_text(
        json.dumps({"provenance": provenance, "test_results": results}, indent=2, default=str),
        encoding="utf-8",
    )
    (resolved_report_dir / "model_comparison_report.md").write_text(
        build_comparison_report(results, provenance), encoding="utf-8"
    )
    pd.Series(xgb.feature_importances_, index=FEATURE_COLUMNS).sort_values(
        ascending=False
    ).to_csv(resolved_report_dir / "xgb_feature_importance.csv", header=["importance"])

    print(f"\nSaved models to {resolved_model_dir} and metrics/reports to {resolved_report_dir}")
    return {"results": results, "provenance": provenance, "artifact_path": str(artifact_path)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=None, help="Path to a PaySim-format CSV (default: data/raw/paysim.csv)")
    parser.add_argument("--source", default=None, help="Dataset source label stored in provenance metadata")
    args = parser.parse_args()
    train_pipeline(data_path=args.data, dataset_source=args.source)


if __name__ == "__main__":
    main()
