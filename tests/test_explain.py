import numpy as np
import pandas as pd
import pytest

from src.explain import shap_contributions, top_factors
from src.features import build_features
from src.llm import TemplateClient, check_grounding, get_client
from src.make_sample_data import make_sample
from src.models import make_xgb


@pytest.fixture(scope="module")
def small_model():
    df = make_sample(6_000)
    X = build_features(df)
    model = make_xgb(10).fit(X, df["isFraud"])
    return X, model


def test_shap_contributions_sum_to_model_margin(small_model):
    X, model = small_model
    contribs, bias = shap_contributions({"xgb": model}, X, return_bias=True)
    margin = model.predict(X, output_margin=True)
    assert np.allclose(contribs.sum(axis=1).to_numpy() + bias, margin, atol=1e-3)


def test_top_factors_sorted_by_absolute_contribution():
    contrib = pd.Series({"a": 0.1, "b": -0.9, "c": 0.5, "d": 0.0})
    x = pd.Series({"a": 1.0, "b": 2.0, "c": 3.0, "d": 4.0})
    out = top_factors(contrib, x, k=3)
    assert [f["feature"] for f in out] == ["b", "c", "a"]
    assert out[0]["pushes"] == "away from fraud"


def _fake_case():
    return {
        "row_id": 7,
        "transaction": {
            "step": 612, "type": "TRANSFER", "amount": 1250000.5, "nameOrig": "C123456789",
            "nameDest": "C987654321", "oldbalanceOrg": 1250000.5, "newbalanceOrig": 0.0,
            "oldbalanceDest": 0.0, "newbalanceDest": 0.0, "hour_of_day": 12,
        },
        "scores": {"risk_score": 0.9712, "xgb_prob": 0.99, "rf_prob": 0.95, "anomaly_score": 0.6, "flagged": 1},
        "top_factors": [
            {"feature": "orig_emptied", "meaning": "Sender account left with zero balance (1 = yes)",
             "value": 1.0, "shap": 2.4, "pushes": "toward fraud"},
            {"feature": "is_night", "meaning": "Transaction happened between 00:00 and 05:59 (1 = yes)",
             "value": 0.0, "shap": -0.3, "pushes": "away from fraud"},
        ],
    }


def test_template_report_is_grounded():
    case = _fake_case()
    text = TemplateClient().generate(case)
    assert "not proof of fraud" in text
    assert check_grounding(text, case) == []


def test_grounding_check_flags_invented_numbers():
    case = _fake_case()
    bad = check_grounding("The account received 999,999 from a third party.", case)
    assert "999,999" in bad


def test_unknown_backend_raises():
    with pytest.raises(ValueError):
        get_client("nope")
