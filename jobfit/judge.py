"""The judge: turn a Job + candidate profile into a validated Verdict.

`score_job` is the one public entry point. It calls the provider layer (real or
mock), validates the raw dict against the `Verdict` schema, and returns it. The
score->label threshold is applied here (not trusted from the model) so it can be
tuned during calibration independently of the model's own judgment.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import Job, Verdict
from .providers import complete


@dataclass
class JudgeConfig:
    """How to run the judge. `threshold` is the fit_score cutoff for good_fit;
    calibration sweeps this against human labels to pick the best operating point."""

    provider: str | None = None   # None=auto, "mock"=offline, else a real provider
    model: str | None = None      # LiteLLM model string when using a real provider
    threshold: int = 60


def score_job(job: Job, profile: str, config: JudgeConfig | None = None) -> Verdict:
    """Score one job against a candidate profile and return a validated Verdict.

    The model proposes fit_score + reasoning; WE decide the binary label from the
    configured threshold, so the decision boundary is auditable and tunable.
    """
    config = config or JudgeConfig()
    raw = complete(job.text, profile, provider=config.provider, model=config.model)

    # Re-derive the label from our threshold rather than trusting the model's,
    # so calibration can move the boundary without re-querying.
    score = int(raw.get("fit_score", 0))
    raw["label"] = "good_fit" if score >= config.threshold else "bad_fit"

    return Verdict.model_validate(raw)


def score_batch(jobs: list[Job], profile: str, config: JudgeConfig | None = None) -> list[Verdict]:
    """Score a list of jobs. Kept simple/sequential for reproducibility; the
    upstream scanner handles concurrency at fetch time, not judge time."""
    return [score_job(j, profile, config) for j in jobs]
