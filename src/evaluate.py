"""Metrics for heavily imbalanced fraud data. Accuracy is deliberately not reported."""
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)


def best_f1_threshold(y_true, scores) -> float:
    """Pick the threshold that maximises F1. Tune this on VALIDATION data only."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(precision[:-1] + recall[:-1], 1e-12, None)
    return float(thresholds[int(np.nanargmax(f1))])


def metrics_at_threshold(y_true, scores, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def full_report(y_true, scores, threshold: float) -> dict:
    out = metrics_at_threshold(y_true, scores, threshold)
    out["pr_auc"] = float(average_precision_score(y_true, scores))
    out["roc_auc"] = float(roc_auc_score(y_true, scores))
    return out


def build_comparison_report(results: dict, provenance: dict) -> str:
    """Format a Markdown model comparison and dataset provenance report."""
    splits = provenance["splits"]
    class_dist = provenance["class_distribution"]
    lines = [
        "# FraudShield AI — Model Comparison & Training Report",
        "",
        f"- **Trained at (UTC):** `{provenance['trained_at']}`",
        f"- **Dataset source:** `{provenance['dataset_source']}`",
        f"- **Dataset filename:** `{provenance['dataset_filename']}`",
        f"- **Dataset SHA-256:** `{provenance['dataset_sha256']}`",
        f"- **Total valid rows:** `{provenance['dataset_row_count']:,}` "
        f"(dropped invalid: `{provenance['dropped_invalid_rows']:,}`)",
        f"- **Overall class balance:** `{class_dist['total']['fraud']:,}` fraudulent / "
        f"`{class_dist['total']['legitimate']:,}` legitimate "
        f"(`{class_dist['total']['fraud_rate']:.4%}`)",
        f"- **Excluded label/leakage columns:** `{', '.join(provenance['excluded_columns'])}`",
        "",
        "## Chronological Splits",
        "",
        "| Split | Rows | Legitimate | Fraud | Fraud Rate | Step Range |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for name in ("train", "validation", "test"):
        sp = splits[name]
        cd = class_dist[name]
        lines.append(
            f"| {name} | {sp['rows']:,} | {cd['legitimate']:,} | {cd['fraud']:,} | "
            f"{cd['fraud_rate']:.4%} | {sp['step_min']}–{sp['step_max']} |"
        )

    lines.extend([
        "",
        "## Held-Out Test Set Model Comparison (Thresholds Tuned on Validation Only)",
        "",
        "| Model | Precision | Recall | F1-score | PR-AUC | ROC-AUC | Threshold | TP | FP | FN | TN |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in ("xgb", "rf", "iso", "ensemble"):
        m = results[name]
        lines.append(
            f"| {name} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | "
            f"{m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['threshold']:.4f} | "
            f"{m['tp']:,} | {m['fp']:,} | {m['fn']:,} | {m['tn']:,} |"
        )

    lines.extend([
        "",
        "## Notes",
        "",
        "- Post-transaction fraud detection scope: uses post-transaction balances (`newbalanceOrig`, `newbalanceDest`).",
        "- `isFlaggedFraud` and `isFraud` are excluded from all model features.",
        "- History feature `dest_prior_txn_count` only counts strictly earlier `step`s.",
        "- The ensemble Fraud Risk Score is a ranking score, not a calibrated probability.",
    ])
    return "\n".join(lines) + "\n"
