"""Score transactions with the trained models. Reused by the report CLI and (later) the app."""
import joblib
import pandas as pd

from . import config
from .features import build_features
from .models import ensemble_score


def load_bundle(path=None) -> dict:
    path = path or (config.MODEL_DIR / "fraud_models.joblib")
    return joblib.load(path)


def score_transactions(df: pd.DataFrame, bundle: dict, index=None, prior_dest_counts=None):
    """Return (scored_df, features) for `df`.

    Features are built on the FULL frame because history features (e.g. the running
    count per destination) need earlier rows. Pass `index` to score only a subset,
    such as the test period, and `prior_dest_counts` to include persisted earlier-step
    history from a database across separate uploads.
    """
    X = build_features(df, prior_dest_counts=prior_dest_counts)
    if index is not None:
        X = X.loc[index]
        df = df.loc[index]

    xgb_p = bundle["xgb"].predict_proba(X)[:, 1]
    rf_p = bundle["rf"].predict_proba(X)[:, 1]
    iso_s = bundle["iso"].score(X)
    risk = ensemble_score(xgb_p, rf_p, iso_s)

    out = df.copy()
    out["xgb_prob"] = xgb_p
    out["rf_prob"] = rf_p
    out["anomaly_score"] = iso_s
    out["risk_score"] = risk
    out["flagged"] = (risk >= bundle["thresholds"]["ensemble"]).astype(int)
    return out, X
