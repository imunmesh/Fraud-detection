"""Grounded LLM explanations for flagged transactions.

Four interchangeable backends:
  - template : no LLM, deterministic text built from the SHAP factors (offline, free)
  - anthropic: Anthropic API (needs `pip install anthropic` and ANTHROPIC_API_KEY)
  - openai   : any OpenAI-compatible endpoint, e.g. Ollama (http://localhost:11434/v1)
               or a hosted API (set OPENAI_API_KEY)
  - gemini   : Google Gemini via the official `google-genai` SDK (set GEMINI_API_KEY;
               optional GEMINI_MODEL, default gemini-4-hydrogen)

The LLM only ever sees one case's JSON (transaction facts, scores, SHAP factors).
`check_grounding` then flags any number in the output that is not in that JSON.
"""
import json
import os
import re
import time
import urllib.request

SYSTEM_PROMPT = """You are an assistant that helps fraud analysts understand why a machine-learning \
model flagged a transaction.

Rules:
- Use ONLY the facts in the JSON case you are given. Do not invent people, merchants, motives, \
locations, dates or numbers.
- Quote numbers exactly as given; do not round them to different units or abbreviate them.
- A positive "shap" value pushed the score toward fraud; a negative value pushed it away.
- The model produces a risk score, not proof. Never state that fraud definitely occurred.
- If the evidence is weak or mixed, say so plainly.
- Amounts are in the dataset's own currency units; do not add a currency symbol.
- hour_of_day and is_night are simulation-hour buckets, not real clock times; never describe them \
as real-world night-time or business hours.
- The risk score is a ranking score from several models, not a calibrated probability of fraud.

Write under these headings, 180 words at most in total:
**Summary** (1-2 sentences)
**Key indicators** (bullets, strongest first)
**Mitigating signals** (bullets, or "None in the top factors")
**Suggested next steps** (2-3 generic analyst actions, e.g. verify with the account holder)"""


def build_user_prompt(case: dict) -> str:
    return "Case data (JSON):\n" + json.dumps(case, indent=2) + "\n\nWrite the report now."


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------
# Errors raised by LLM backends that can fail at runtime (currently Gemini).
# `ResilientExplainer` catches `LLMError` and falls back to the offline template.
class LLMError(Exception):
    """Base class for LLM backend failures."""


class LLMSetupError(LLMError):
    """The backend cannot start (missing SDK or credentials)."""


class MissingAPIKeyError(LLMSetupError):
    """The API key environment variable is not set."""


class LLMAuthError(LLMError):
    """The API rejected the credentials."""


class RateLimitError(LLMError):
    """The API rate limit or quota was hit and retries were exhausted."""


class LLMAPIError(LLMError):
    """Any other API, network or server failure."""


class LLMResponseError(LLMError):
    """The API answered but returned no usable text (empty or blocked)."""


class BaseClient:
    def complete(self, system: str, user: str) -> str:
        raise NotImplementedError

    def generate(self, case: dict) -> str:
        return self.complete(SYSTEM_PROMPT, build_user_prompt(case))


def _fmt(x: float) -> str:
    return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.2f}"


def template_report(case: dict) -> str:
    t, s = case["transaction"], case["scores"]
    up = [f for f in case["top_factors"] if f["shap"] > 0]
    down = [f for f in case["top_factors"] if f["shap"] <= 0]

    def line(f):
        return f"- {f['meaning']}: {_fmt(f['value'])} (contribution {f['shap']:+.2f})"

    out = [
        f"**Summary**\nA {t['type']} of {_fmt(t['amount'])} from {t['nameOrig']} to {t['nameDest']} "
        f"at step {t['step']} (simulation hour bucket {t['hour_of_day']}) received a risk score of {s['risk_score']:.2f}"
        f" and was {'flagged' if s['flagged'] else 'not flagged'} by the model. This is a model "
        "estimate, not proof of fraud.",
        "**Key indicators**\n" + ("\n".join(line(f) for f in up) if up else "- None in the top factors"),
        "**Mitigating signals**\n" + ("\n".join(line(f) for f in down) if down else "- None in the top factors"),
        "**Suggested next steps**\n- Verify the transaction with the account holder.\n"
        "- Review other recent activity on both accounts.\n"
        "- Escalate per your fraud-handling policy if the details do not check out.",
    ]
    return "\n\n".join(out)


class TemplateClient(BaseClient):
    def generate(self, case: dict) -> str:
        return template_report(case)


class AnthropicClient(BaseClient):
    def __init__(self, model: str | None = None):
        try:
            import anthropic
        except ImportError as e:
            raise RuntimeError("Install the SDK first: pip install anthropic") from e
        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

    def complete(self, system: str, user: str) -> str:
        msg = self.client.messages.create(
            model=self.model, max_tokens=700, temperature=0,
            system=system, messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if b.type == "text")


class OpenAICompatClient(BaseClient):
    """Works with Ollama, vLLM, LM Studio, OpenAI, and other /chat/completions servers."""

    def __init__(self, model: str | None = None, base_url: str | None = None):
        self.model = model or os.getenv("OPENAI_MODEL", "llama3.1")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")).rstrip("/")
        self.api_key = os.getenv("OPENAI_API_KEY", "not-needed-for-local")

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": 700,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.load(resp)["choices"][0]["message"]["content"]


GEMINI_DEFAULT_MODEL = "gemini-4-hydrogen"
MAX_PROMPT_CHARS = 20_000  # one case is ~2 KB; this guards against sending bulk data by mistake
MAX_OUTPUT_TOKENS = 2048  # headroom so reasoning tokens cannot starve the ~180-word report
_REQUIRED_CASE_KEYS = ("transaction", "scores", "top_factors")


def _validate_case(case) -> None:
    """Only a single transaction case may be sent to an external LLM."""
    if not isinstance(case, dict) or not all(k in case for k in _REQUIRED_CASE_KEYS):
        raise ValueError(
            "generate() expects a single case dict with keys "
            f"{_REQUIRED_CASE_KEYS}; refusing to send anything else to Gemini."
        )


class GeminiClient(BaseClient):
    """Google Gemini through the official `google-genai` SDK.

    Configuration (environment variables, never hard-coded):
      GEMINI_API_KEY  required
      GEMINI_MODEL    optional, default "gemini-4-hydrogen"

    Only the system prompt and ONE case (transaction facts, model scores, SHAP factors)
    are sent per request, never the dataset. Rate limits (429) and server errors (5xx)
    are retried with exponential backoff; everything else raises a typed `LLMError`.
    """

    def __init__(self, model: str | None = None, api_key: str | None = None, client=None,
                 max_retries: int = 3, backoff_seconds: float = 2.0,
                 timeout_seconds: float = 60.0, sleep=time.sleep):
        self.model = model or os.getenv("GEMINI_MODEL") or GEMINI_DEFAULT_MODEL
        self.max_retries = max(1, int(max_retries))
        self.backoff_seconds = backoff_seconds
        self._sleep = sleep
        try:
            from google import genai
            from google.genai import errors, types
        except ImportError as e:
            raise LLMSetupError("Install the SDK first: pip install google-genai") from e
        self._errors, self._types = errors, types

        self._api_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
        if client is not None:  # injected (used by tests)
            self._client = client
        else:
            if not self._api_key:
                raise MissingAPIKeyError(
                    "GEMINI_API_KEY is not set. Export it in your shell (see README); "
                    "do not hard-code it or commit it."
                )
            self._client = genai.Client(
                api_key=self._api_key,
                http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
            )

    def generate(self, case: dict) -> str:
        _validate_case(case)
        return super().generate(case)

    def complete(self, system: str, user: str) -> str:
        if len(system) + len(user) > MAX_PROMPT_CHARS:
            raise ValueError(
                f"Prompt is {len(system) + len(user):,} characters (limit {MAX_PROMPT_CHARS:,}). "
                "Only a single transaction case should be sent to Gemini."
            )
        config = self._types.GenerateContentConfig(
            system_instruction=system, temperature=0.0, max_output_tokens=MAX_OUTPUT_TOKENS
        )
        response = self._call_with_retries(user, config)
        text = (getattr(response, "text", None) or "").strip()
        if not text:
            candidates = getattr(response, "candidates", None) or []
            reason = getattr(candidates[0], "finish_reason", None) if candidates else None
            raise LLMResponseError(
                f"Gemini returned no text (finish reason: {reason or 'unknown'}); "
                "the response may have been blocked or truncated."
            )
        return text

    # -- internals ---------------------------------------------------------
    def _clean(self, text) -> str:
        text = str(text)
        if self._api_key:
            text = text.replace(self._api_key, "***")
        return text[:200]

    def _call_with_retries(self, contents: str, config):
        last: LLMError | None = None
        cause: BaseException | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return self._client.models.generate_content(
                    model=self.model, contents=contents, config=config
                )
            except self._errors.APIError as e:
                code = getattr(e, "code", None)
                msg = self._clean(getattr(e, "message", None) or e)
                if code in (401, 403) or (code == 400 and "api key" in msg.lower()):
                    raise LLMAuthError(
                        f"Gemini rejected the API key (HTTP {code}). Check GEMINI_API_KEY."
                    ) from e
                if code == 404:
                    raise LLMAPIError(
                        f"Gemini model '{self.model}' was not found (HTTP 404). "
                        "Check GEMINI_MODEL or --model."
                    ) from e
                if code == 429:
                    last = RateLimitError(
                        f"Gemini rate limit or quota hit (HTTP 429) after {attempt} attempt(s). "
                        "Wait and retry, lower --n, or use --backend template."
                    )
                elif isinstance(code, int) and code >= 500:
                    last = LLMAPIError(f"Gemini server error (HTTP {code}) after {attempt} attempt(s): {msg}")
                else:
                    raise LLMAPIError(f"Gemini API error (HTTP {code}): {msg}") from e
                cause = e
            except OSError as e:  # includes TimeoutError and ConnectionError
                last = LLMAPIError(f"Network error calling Gemini: {type(e).__name__}")
                cause = e
            except Exception as e:  # unknown transport/SDK failure: wrap, do not retry
                raise LLMAPIError(f"Unexpected error calling Gemini: {type(e).__name__}: {self._clean(e)}") from e

            if attempt < self.max_retries:
                self._sleep(self.backoff_seconds * 2 ** (attempt - 1))
        raise last from cause


def get_client(backend: str = "template", model: str | None = None, base_url: str | None = None) -> BaseClient:
    if backend == "template":
        return TemplateClient()
    if backend == "anthropic":
        return AnthropicClient(model)
    if backend == "openai":
        return OpenAICompatClient(model, base_url)
    if backend == "gemini":
        return GeminiClient(model)
    raise ValueError(f"Unknown backend '{backend}'. Use template, anthropic, openai or gemini.")


class ResilientExplainer:
    """Wrap an LLM client so one bad call never loses the report.

    If the client raises an `LLMError`, that case gets the offline template explanation
    and a note saying why. After a credential/setup error, or `max_consecutive_failures`
    failures in a row (e.g. a persistent rate limit), the LLM is skipped for the remaining
    cases so the run does not sit through repeated retries. Non-LLM errors (bugs, invalid
    input) are not swallowed.
    """

    def __init__(self, client: BaseClient, max_consecutive_failures: int = 2):
        self.client = client
        self.max_consecutive_failures = max_consecutive_failures
        self.failures = 0
        self.disabled_reason: str | None = None

    def explain(self, case: dict) -> tuple[str, str | None]:
        """Return (text, note). `note` is None unless the template fallback was used."""
        if isinstance(self.client, TemplateClient):
            return self.client.generate(case), None
        if self.disabled_reason:
            return template_report(case), f"Template fallback used ({self.disabled_reason})"
        try:
            text = self.client.generate(case)
        except LLMError as e:
            self.failures += 1
            reason = f"{type(e).__name__}: {e}"
            if isinstance(e, (LLMAuthError, LLMSetupError)) or self.failures >= self.max_consecutive_failures:
                self.disabled_reason = reason
            return template_report(case), f"Template fallback used ({reason})"
        self.failures = 0
        return text, None


# ---------------------------------------------------------------------------
# Grounding check
# ---------------------------------------------------------------------------
_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _collect_numbers(obj, out: set) -> None:
    if isinstance(obj, dict):
        for v in obj.values():
            _collect_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_numbers(v, out)
    elif isinstance(obj, bool):
        return
    elif isinstance(obj, (int, float)):
        out.add(float(obj))
    elif isinstance(obj, str):
        for m in _NUM.findall(obj):
            out.add(float(m.replace(",", "")))


def check_grounding(text: str, case: dict) -> list[str]:
    """Return numbers in `text` that cannot be traced to the case JSON.

    A heuristic, not a proof: it catches invented figures but not invented claims,
    and it may flag legitimate rewordings such as '1.2 million'. Small whole numbers
    (<= 10) are ignored because they are usually list counts.
    """
    allowed: set = set()
    _collect_numbers(case, allowed)
    for v in case["scores"].values():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            allowed.add(float(v) * 100)  # percentage form
    for f in case["top_factors"]:
        allowed.add(abs(f["shap"]))

    unsupported = []
    for raw in _NUM.findall(text):
        x = float(raw.replace(",", ""))
        if x <= 10 and x.is_integer():
            continue
        if not any(abs(x - a) <= max(0.01 * abs(a), 0.005) for a in allowed):
            unsupported.append(raw)
    return unsupported
