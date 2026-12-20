"""Tests for the Gemini backend. Everything is mocked: no API key, no network."""
import sys

import pandas as pd
import pytest
from google import genai
from google.genai import errors

from src import llm, report
from src.llm import (
    GEMINI_DEFAULT_MODEL,
    SYSTEM_PROMPT,
    BaseClient,
    GeminiClient,
    LLMAPIError,
    LLMAuthError,
    LLMResponseError,
    MissingAPIKeyError,
    RateLimitError,
    ResilientExplainer,
    TemplateClient,
    build_user_prompt,
    check_grounding,
    get_client,
    template_report,
)

DUMMY_KEY = "dummy-key-not-real"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)


def _case():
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
            {"feature": "is_night", "meaning": "Simulation hour bucket is 0-5 (1 = yes)",
             "value": 0.0, "shap": -0.3, "pushes": "away from fraud"},
        ],
    }


# --- fakes ------------------------------------------------------------------
class FakeResponse:
    def __init__(self, text):
        self.text = text
        self.candidates = []


class FakeModels:
    """Stands in for client.models. Outcomes are consumed in order; the last one repeats."""

    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self.outcomes[min(len(self.calls) - 1, len(self.outcomes) - 1)]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class FakeClient:
    def __init__(self, *outcomes):
        self.models = FakeModels(outcomes)


def _gemini(*outcomes, **kwargs):
    fake = FakeClient(*outcomes)
    sleeps = []
    kwargs.setdefault("backoff_seconds", 1.0)
    client = GeminiClient(client=fake, api_key=DUMMY_KEY, sleep=sleeps.append, **kwargs)
    return client, fake, sleeps


def _api_error(cls, code, message="boom", status="ERR"):
    return cls(code, {"error": {"code": code, "message": message, "status": status}})


def _rate_limit():
    return _api_error(errors.ClientError, 429, "quota exceeded", "RESOURCE_EXHAUSTED")


# --- configuration ----------------------------------------------------------
def test_default_model_is_gemini_4_hydrogen():
    client, _, _ = _gemini(FakeResponse("ok"))
    assert GEMINI_DEFAULT_MODEL == "gemini-4-hydrogen"
    assert client.model == "gemini-4-hydrogen"


def test_model_comes_from_env_then_argument(monkeypatch):
    monkeypatch.setenv("GEMINI_MODEL", "env-model")
    assert _gemini(FakeResponse("ok"))[0].model == "env-model"
    assert _gemini(FakeResponse("ok"), model="arg-model")[0].model == "arg-model"


def test_missing_api_key_raises_clear_error():
    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY"):
        GeminiClient()


def test_blank_api_key_counts_as_missing(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "   ")
    with pytest.raises(MissingAPIKeyError):
        GeminiClient()


def test_api_key_is_read_from_environment(monkeypatch):
    seen = {}

    class FakeGenaiClient:
        def __init__(self, **kwargs):
            seen.update(kwargs)
            self.models = FakeModels([FakeResponse("ok")])

    monkeypatch.setattr(genai, "Client", FakeGenaiClient)
    monkeypatch.setenv("GEMINI_API_KEY", DUMMY_KEY)
    client = GeminiClient()
    assert seen["api_key"] == DUMMY_KEY
    client.generate(_case())
    assert DUMMY_KEY not in client._client.models.calls[0]["contents"]  # key never goes in the prompt


def test_get_client_supports_gemini(monkeypatch):
    monkeypatch.setattr(genai, "Client", lambda **kw: FakeClient(FakeResponse("ok")))
    monkeypatch.setenv("GEMINI_API_KEY", DUMMY_KEY)
    assert isinstance(get_client("gemini"), GeminiClient)
    assert get_client("gemini", model="custom").model == "custom"
    with pytest.raises(ValueError, match="gemini"):
        get_client("nope")


# --- what is sent -----------------------------------------------------------
def test_sends_only_system_prompt_and_the_single_case():
    case = _case()
    client, fake, _ = _gemini(FakeResponse("**Summary** fine"))
    out = client.generate(case)
    call = fake.models.calls[0]
    assert out == "**Summary** fine"
    assert call["model"] == "gemini-4-hydrogen"
    assert call["contents"] == build_user_prompt(case)  # exactly the case, nothing else
    assert call["config"].system_instruction == SYSTEM_PROMPT
    assert len(call["contents"]) < 5_000


def test_request_is_deterministic_and_has_output_headroom():
    client, fake, _ = _gemini(FakeResponse("ok"))
    client.generate(_case())
    config = fake.models.calls[0]["config"]
    assert config.temperature == 0.0
    assert config.max_output_tokens == llm.MAX_OUTPUT_TOKENS


def test_existing_grounding_instructions_are_preserved():
    assert "Use ONLY the facts" in SYSTEM_PROMPT
    assert "not a calibrated probability" in SYSTEM_PROMPT
    assert "simulation-hour" in SYSTEM_PROMPT


@pytest.mark.parametrize("bad", [pd.DataFrame({"a": [1, 2]}), {"transaction": {}}, "text", None])
def test_rejects_anything_that_is_not_a_single_case(bad):
    client, fake, _ = _gemini(FakeResponse("ok"))
    with pytest.raises(ValueError, match="single case"):
        client.generate(bad)
    assert fake.models.calls == []


def test_oversized_prompt_is_refused_before_any_request():
    client, fake, _ = _gemini(FakeResponse("ok"))
    with pytest.raises(ValueError, match="limit"):
        client.complete("system", "x" * (llm.MAX_PROMPT_CHARS + 1))
    assert fake.models.calls == []


# --- error handling ---------------------------------------------------------
def test_rate_limit_is_retried_with_backoff_then_succeeds():
    client, fake, sleeps = _gemini(_rate_limit(), _rate_limit(), FakeResponse("done"), max_retries=3)
    assert client.generate(_case()) == "done"
    assert len(fake.models.calls) == 3
    assert sleeps == [1.0, 2.0]


def test_rate_limit_exhausted_raises_rate_limit_error():
    client, fake, sleeps = _gemini(_rate_limit(), max_retries=3)
    with pytest.raises(RateLimitError, match="429"):
        client.generate(_case())
    assert len(fake.models.calls) == 3
    assert sleeps == [1.0, 2.0]  # no pointless sleep after the final attempt


def test_server_errors_are_retried_then_raise_api_error():
    client, fake, _ = _gemini(_api_error(errors.ServerError, 503, "unavailable"), max_retries=3)
    with pytest.raises(LLMAPIError, match="503") as exc:
        client.generate(_case())
    assert not isinstance(exc.value, RateLimitError)
    assert len(fake.models.calls) == 3


def test_network_timeout_is_retried():
    client, fake, sleeps = _gemini(TimeoutError("slow"), FakeResponse("ok"), max_retries=3)
    assert client.generate(_case()) == "ok"
    assert len(fake.models.calls) == 2
    assert sleeps == [1.0]


@pytest.mark.parametrize("error", [
    _api_error(errors.ClientError, 403, "denied", "PERMISSION_DENIED"),
    _api_error(errors.ClientError, 401, "unauthenticated", "UNAUTHENTICATED"),
    _api_error(errors.ClientError, 400, "API key not valid. Please pass a valid API key.", "INVALID_ARGUMENT"),
])
def test_rejected_key_raises_auth_error_without_retry(error):
    client, fake, _ = _gemini(error, max_retries=3)
    with pytest.raises(LLMAuthError, match="GEMINI_API_KEY"):
        client.generate(_case())
    assert len(fake.models.calls) == 1


def test_unknown_model_gives_actionable_error():
    client, fake, _ = _gemini(_api_error(errors.ClientError, 404, "not found", "NOT_FOUND"), model="no-such-model")
    with pytest.raises(LLMAPIError, match="no-such-model.*GEMINI_MODEL"):
        client.generate(_case())
    assert len(fake.models.calls) == 1


def test_other_client_errors_are_not_retried():
    client, fake, _ = _gemini(_api_error(errors.ClientError, 400, "bad request", "INVALID_ARGUMENT"))
    with pytest.raises(LLMAPIError, match="400"):
        client.generate(_case())
    assert len(fake.models.calls) == 1


def test_unexpected_sdk_failure_is_wrapped_not_retried():
    client, fake, _ = _gemini(RuntimeError("weird"))
    with pytest.raises(LLMAPIError, match="RuntimeError"):
        client.generate(_case())
    assert len(fake.models.calls) == 1


@pytest.mark.parametrize("text", ["", "   ", None])
def test_empty_response_raises_response_error(text):
    client, _, _ = _gemini(FakeResponse(text))
    with pytest.raises(LLMResponseError):
        client.generate(_case())


def test_api_key_is_redacted_from_error_messages():
    err = _api_error(errors.ClientError, 400, f"bad request for {DUMMY_KEY}", "INVALID_ARGUMENT")
    client, _, _ = _gemini(err)
    with pytest.raises(LLMAPIError) as exc:
        client.generate(_case())
    assert DUMMY_KEY not in str(exc.value)


def test_mocked_gemini_output_goes_through_the_grounding_check():
    case = _case()
    good = "**Summary** A TRANSFER of 1,250,000.50 scored 0.97."
    invented = good + " It also moved 777,777 to another account."
    client_good, _, _ = _gemini(FakeResponse(good))
    client_bad, _, _ = _gemini(FakeResponse(invented))
    assert check_grounding(client_good.generate(case), case) == []
    assert check_grounding(client_bad.generate(case), case) == ["777,777"]


# --- offline fallback -------------------------------------------------------
def test_template_backend_still_works_offline():
    case = _case()
    assert TemplateClient().generate(case) == template_report(case)
    assert ResilientExplainer(TemplateClient()).explain(case) == (template_report(case), None)


def test_explainer_passes_through_successful_gemini_output():
    client, _, _ = _gemini(FakeResponse("llm text"))
    assert ResilientExplainer(client).explain(_case()) == ("llm text", None)


def test_explainer_falls_back_to_template_on_rate_limit():
    case = _case()
    client, _, _ = _gemini(_rate_limit(), max_retries=1)
    text, note = ResilientExplainer(client).explain(case)
    assert text == template_report(case)
    assert "RateLimitError" in note


def test_explainer_stops_calling_gemini_after_auth_error():
    client, fake, _ = _gemini(_api_error(errors.ClientError, 403, "denied", "PERMISSION_DENIED"))
    explainer = ResilientExplainer(client)
    for _ in range(3):
        text, note = explainer.explain(_case())
        assert text == template_report(_case())
        assert note
    assert len(fake.models.calls) == 1


def test_explainer_stops_after_consecutive_failures():
    client, fake, _ = _gemini(_rate_limit(), max_retries=1)
    explainer = ResilientExplainer(client, max_consecutive_failures=2)
    for _ in range(4):
        explainer.explain(_case())
    assert len(fake.models.calls) == 2  # circuit opened after two failures in a row


def test_explainer_success_resets_the_failure_count():
    client, fake, _ = _gemini(_rate_limit(), FakeResponse("good"), _rate_limit(), max_retries=1)
    explainer = ResilientExplainer(client, max_consecutive_failures=2)
    notes = [explainer.explain(_case())[1] for _ in range(3)]
    assert [n is None for n in notes] == [False, True, False]
    assert explainer.disabled_reason is None
    assert len(fake.models.calls) == 3


def test_explainer_does_not_swallow_programming_errors():
    class Broken(BaseClient):
        def generate(self, case):
            raise ValueError("bug")

    with pytest.raises(ValueError):
        ResilientExplainer(Broken()).explain(_case())


# --- report CLI -------------------------------------------------------------
def test_report_cli_accepts_gemini_and_fails_fast_without_key(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["report", "--backend", "gemini"])
    with pytest.raises(SystemExit) as exc:
        report.main()
    message = str(exc.value.code)
    assert "GEMINI_API_KEY" in message
    assert "--backend template" in message
