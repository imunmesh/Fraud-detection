"""Per-transaction explanations from XGBoost's exact TreeSHAP values.

XGBoost computes SHAP contributions natively (`pred_contribs=True`), so no extra
dependency is needed. Positive values push the prediction toward fraud.
"""
import pandas as pd
import xgboost as xgb

FEATURE_DESCRIPTIONS = {
    "amount": "Transaction amount",
    "log_amount": "Transaction amount (log scale)",
    "oldbalanceOrg": "Sender's balance before the transaction",
    "newbalanceOrig": "Sender's balance after the transaction",
    "oldbalanceDest": "Receiver's balance before the transaction",
    "newbalanceDest": "Receiver's balance after the transaction",
    "error_balance_orig": "Sender-side accounting mismatch (new balance + amount - old balance; 0 when consistent)",
    "error_balance_dest": "Receiver-side accounting mismatch (old balance + amount - new balance; 0 when consistent)",
    "amount_to_balance_orig": "Share of the sender's balance that was moved (1 = whole balance)",
    "orig_emptied": "Sender account left with zero balance (1 = yes)",
    "dest_was_empty": "Receiving account had zero balance beforehand (1 = yes)",
    "hour_of_day": "Simulation hour bucket (step mod 24, 0-23); not a verified real-world clock time",
    "is_night": "Simulation hour bucket is 0-5 (1 = yes); not a verified real-world night",
    "dest_prior_txn_count": "Transactions to the same destination in strictly earlier simulation steps",
    "dest_is_merchant": "Destination is a merchant account (1 = yes)",
    "type_CASH_IN": "Transaction type is CASH_IN (1 = yes)",
    "type_CASH_OUT": "Transaction type is CASH_OUT (1 = yes)",
    "type_DEBIT": "Transaction type is DEBIT (1 = yes)",
    "type_PAYMENT": "Transaction type is PAYMENT (1 = yes)",
    "type_TRANSFER": "Transaction type is TRANSFER (1 = yes)",
}

TX_FIELDS = [
    "step", "type", "amount", "nameOrig", "nameDest",
    "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
]


def describe(feature: str) -> str:
    return FEATURE_DESCRIPTIONS.get(feature, feature)


def _py(v):
    return v.item() if hasattr(v, "item") else v


def shap_contributions(bundle: dict, X: pd.DataFrame, return_bias: bool = False):
    """Per-row, per-feature SHAP values for the XGBoost model (log-odds scale)."""
    booster = bundle["xgb"].get_booster()
    raw = booster.predict(xgb.DMatrix(X), pred_contribs=True)  # last column = bias
    contribs = pd.DataFrame(raw[:, :-1], columns=X.columns, index=X.index)
    if return_bias:
        return contribs, raw[:, -1]
    return contribs


def top_factors(contrib_row: pd.Series, x_row: pd.Series, k: int = 5) -> list[dict]:
    order = contrib_row.abs().sort_values(ascending=False).index[:k]
    return [
        {
            "feature": f,
            "meaning": describe(f),
            "value": float(x_row[f]),
            "shap": round(float(contrib_row[f]), 4),
            "pushes": "toward fraud" if contrib_row[f] > 0 else "away from fraud",
        }
        for f in order
    ]


def build_cases(scored: pd.DataFrame, X: pd.DataFrame, contribs: pd.DataFrame,
                n: int = 10, top_k: int = 5):
    """Turn the n riskiest transactions into JSON-friendly 'cases' for the LLM.

    The true label (if present) is returned separately and is never put in a case,
    so the explanation cannot lean on ground truth.
    """
    top = scored.sort_values("risk_score", ascending=False).head(n)
    cases, truth = [], {}
    for idx, row in top.iterrows():
        tx = {f: _py(row[f]) for f in TX_FIELDS}
        tx["hour_of_day"] = int(X.loc[idx, "hour_of_day"])
        cases.append({
            "row_id": int(idx),
            "transaction": tx,
            "scores": {
                "risk_score": round(float(row["risk_score"]), 4),
                "xgb_prob": round(float(row["xgb_prob"]), 4),
                "rf_prob": round(float(row["rf_prob"]), 4),
                "anomaly_score": round(float(row["anomaly_score"]), 4),
                "flagged": int(row["flagged"]),
            },
            "top_factors": top_factors(contribs.loc[idx], X.loc[idx], top_k),
        })
        if "isFraud" in scored.columns:
            truth[int(idx)] = int(row["isFraud"])
    return cases, truth
