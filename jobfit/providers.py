"""Multi-provider LLM layer via LiteLLM, with a deterministic offline mock.

Design goal: the whole repo must be runnable — and its tests green — WITHOUT any
API key. So the judge always goes through `complete()`, which:

  * uses a deterministic, rule-based MOCK when no key is set or provider="mock"
    (this is what CI runs), and
  * routes to real providers (Anthropic / OpenAI / Gemini / Ollama / ...) through
    LiteLLM's single OpenAI-shaped interface when a key IS present.

The mock is intentionally simple and transparent (keyword heuristics over the
job text): it exists to exercise the plumbing and make calibration reproducible
offline, NOT to be a good judge. Real evaluation uses a real model.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass


@dataclass
class Provider:
    """A named model config. `model` is a LiteLLM model string, e.g.
    'anthropic/claude-sonnet-4-5', 'openai/gpt-4.1-mini', 'ollama/llama3.1'."""

    name: str
    model: str
    approx_cost_per_1k_in: float = 0.0   # USD / 1k input tokens (for the cost table)
    approx_cost_per_1k_out: float = 0.0  # USD / 1k output tokens


# A small default matrix used by the cost/latency comparison. Prices are
# illustrative and easy to update; the point is the *method*, not the exact cents.
DEFAULT_MATRIX = [
    Provider("claude-haiku", "anthropic/claude-haiku-4-5", 0.001, 0.005),
    Provider("claude-sonnet", "anthropic/claude-sonnet-4-5", 0.003, 0.015),
    Provider("gpt-4.1-mini", "openai/gpt-4.1-mini", 0.0004, 0.0016),
    Provider("ollama-local", "ollama/llama3.1", 0.0, 0.0),
]


def _has_key() -> bool:
    return any(os.getenv(k) for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"))


def use_mock(provider: str | None) -> bool:
    """Decide whether to use the offline mock. Explicit 'mock' always mocks;
    otherwise we mock only when no API key is available."""
    if provider == "mock":
        return True
    if provider and provider != "mock":
        return False
    return not _has_key()


# ---------------------------------------------------------------- mock judge ---
_GOOD = ["technical program manager", "tpm", "ai", "ml", "platform", "conversational",
         "senior", "staff", "principal"]
_BAD = ["intern", "junior", "new grad", "unpaid", "part-time", "entry level", "entry-level"]


def _mock_verdict(job_text: str, profile: str) -> dict:
    """Deterministic, transparent heuristic verdict. Same input -> same output,
    so calibration is reproducible in CI. This is NOT a good judge; it's a
    stand-in that exercises the pipeline offline."""
    t = job_text.lower()
    score = 50
    for kw in _GOOD:
        if kw in t:
            score += 7
    for kw in _BAD:
        if kw in t:
            score -= 25
    score = max(0, min(100, score))

    if any(k in t for k in ("intern", "junior", "new grad", "entry")):
        seniority = "under"
    elif any(k in t for k in ("vp", "vice president", "director", "head of")):
        seniority = "over"
    else:
        seniority = "match"

    gaps = []
    if "phd" in t or "ph.d" in t:
        gaps.append("PhD required")
    if "10+ years" in t or "12+ years" in t:
        gaps.append("Very senior YoE bar")

    label = "good_fit" if score >= 60 else "bad_fit"
    return {
        "fit_score": score,
        "label": label,
        "seniority_match": seniority,
        "must_have_gaps": gaps,
        "rationale": f"[mock] keyword-heuristic score={score}; "
                     f"{'meets' if label == 'good_fit' else 'below'} threshold.",
    }


# --------------------------------------------------------------- real caller ---
_JUDGE_INSTRUCTIONS = (
    "You are a rigorous hiring-fit judge. Given a CANDIDATE PROFILE and a JOB "
    "POSTING, decide fit. Return ONLY a JSON object with keys: fit_score (0-100 "
    "int), label ('good_fit'|'bad_fit'), seniority_match ('under'|'match'|'over'), "
    "must_have_gaps (list of strings), rationale (1-2 sentences). Be strict about "
    "hard must-have requirements the candidate clearly lacks."
)


def _real_verdict(job_text: str, profile: str, model: str) -> dict:
    """Call a real model through LiteLLM and parse its JSON verdict."""
    import litellm  # imported lazily so the mock path needs no dependency

    resp = litellm.completion(
        model=model,
        messages=[
            {"role": "system", "content": _JUDGE_INSTRUCTIONS},
            {"role": "user", "content": f"CANDIDATE PROFILE:\n{profile}\n\nJOB POSTING:\n{job_text}"},
        ],
        temperature=0,
        response_format={"type": "json_object"},
    )
    content = resp["choices"][0]["message"]["content"]
    return _extract_json(content)


def _extract_json(content: str) -> dict:
    """Pull the first JSON object out of a model response, tolerating fences."""
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```[a-z]*\n?|\n?```$", "", content).strip()
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))


def complete(job_text: str, profile: str, *, provider: str | None = None,
             model: str | None = None) -> dict:
    """Return a raw verdict dict for (job, profile). Routes to mock or a real
    provider. `provider='mock'` forces the offline path; a real `model` string
    (LiteLLM format) is used when a key is available."""
    if use_mock(provider):
        return _mock_verdict(job_text, profile)
    return _real_verdict(job_text, profile, model or "anthropic/claude-sonnet-4-5")
