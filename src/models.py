"""Model definitions: XGBoost, Random Forest, Isolation Forest, and the ensemble."""
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from xgboost import XGBClassifier

from . import config


def make_xgb(scale_pos_weight: float) -> XGBClassifier:
    return XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,  # handles class imbalance
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=-1,
        random_state=config.SEED,
    )


def make_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=config.SEED,
    )


class IsolationScorer:
    """Unsupervised anomaly score scaled to [0, 1] (higher = more anomalous).

    Fit without labels. Scaling bounds come from the training scores only.
    """

    def __init__(self):
        self.model = IsolationForest(
            n_estimators=200, contamination="auto", n_jobs=-1, random_state=config.SEED
        )
        self.lo_ = 0.0
        self.hi_ = 1.0

    def fit(self, X):
        self.model.fit(X)
        raw = -self.model.score_samples(X)
        self.lo_, self.hi_ = np.percentile(raw, [1, 99.9])
        return self

    def score(self, X) -> np.ndarray:
        raw = -self.model.score_samples(X)
        return np.clip((raw - self.lo_) / (self.hi_ - self.lo_ + 1e-12), 0, 1)


def ensemble_score(xgb_p, rf_p, iso_s, weights=config.ENSEMBLE_WEIGHTS) -> np.ndarray:
    """Weighted blend of the three scores into one Fraud Risk Score in [0, 1].

    This is a ranking score, NOT a calibrated fraud probability: the inputs are two
    classifier outputs (trained with class weights and downsampled negatives) and one
    rescaled anomaly score, which are not the same kind of quantity.
    """
    return weights["xgb"] * xgb_p + weights["rf"] * rf_p + weights["iso"] * iso_s
