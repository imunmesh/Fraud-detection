import numpy as np
import pandas as pd
import pytest

from src.data import time_split
from src.features import FEATURE_COLUMNS, build_features
from src.make_sample_data import make_sample


def test_time_split_has_no_overlap_and_is_ordered():
    df = make_sample(5_000)
    train, val, test = time_split(df)
    assert len(train) + len(val) + len(test) == len(df)
    assert train["step"].max() < val["step"].min()
    assert val["step"].max() < test["step"].min()


def test_features_have_expected_columns_and_no_nans():
    df = make_sample(5_000)
    X = build_features(df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert not X.isna().any().any()


def test_dest_prior_count_only_looks_backwards():
    df = make_sample(5_000)
    X = build_features(df)
    first_seen = ~df["nameDest"].duplicated()
    assert (X.loc[first_seen, "dest_prior_txn_count"] == 0).all()
    assert np.all(X["dest_prior_txn_count"] >= 0)


def _tiny(dest_steps):
    rows = [
        dict(step=s, type="TRANSFER", amount=10.0, nameOrig=f"C{i}", oldbalanceOrg=10.0,
             newbalanceOrig=0.0, nameDest=d, oldbalanceDest=0.0, newbalanceDest=10.0)
        for i, (d, s) in enumerate(dest_steps)
    ]
    return pd.DataFrame(rows)


def test_dest_history_ignores_same_step_rows():
    df = _tiny([("C1", 1), ("C1", 1), ("C2", 1), ("C1", 2), ("C1", 2), ("C1", 2), ("C1", 5)])
    X = build_features(df)
    # Same-step rows never count as history for each other.
    assert X["dest_prior_txn_count"].tolist() == [0, 0, 0, 2, 2, 2, 5]


def test_build_features_rejects_unsorted_input():
    df = _tiny([("C1", 5), ("C1", 1)])
    with pytest.raises(ValueError):
        build_features(df)
