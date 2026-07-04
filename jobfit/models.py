"""Data models for JobFit Judge.

`Job` mirrors the minimal normalized posting shape from the upstream scanner
(clean-room re-implementation — no private code, no secrets). `Verdict` is the
structured, schema-validated output the judge must emit; forcing the model to
fill this Pydantic model is what makes the judge's output machine-checkable
rather than free text.
"""

from __future__ import annotations

import hashlib
import re
from typing import Literal

from pydantic import BaseModel, Field


def _norm(text: str | None) -> str:
    """Lowercase + collapse whitespace, for stable keys and matching."""
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip().lower()


class Job(BaseModel):
    """A single normalized job posting — the unit the judge scores."""

    company: str
    title: str
    url: str = ""
    location: str = ""
    remote: bool | None = None
    department: str = ""
    team: str = ""
    employment_type: str = ""
    description: str = ""
    posted_at: str = ""

    @property
    def dedupe_key(self) -> str:
        """Stable per-posting identity (URL-first, else company|title|location)."""
        if self.url:
            return hashlib.sha1(self.url.strip().rstrip("/").lower().encode()).hexdigest()
        raw = f"{_norm(self.company)}|{_norm(self.title)}|{_norm(self.location)}"
        return hashlib.sha1(raw.encode()).hexdigest()

    @property
    def text(self) -> str:
        """Concatenated text the judge reasons over."""
        return f"{self.title}\n{self.department} {self.team}\n{self.location}\n\n{self.description}".strip()


class Verdict(BaseModel):
    """Structured judge output. The judge MUST return exactly this shape.

    `fit_score` is a 0-100 continuous score; `label` is the binary decision we
    calibrate against human ground truth. Keeping both lets us tune the
    score->label threshold separately from the model's reasoning.
    """

    fit_score: int = Field(ge=0, le=100, description="0-100 overall fit for the candidate profile")
    label: Literal["good_fit", "bad_fit"] = Field(description="Binary decision at the judge's chosen threshold")
    seniority_match: Literal["under", "match", "over"] = Field(
        description="Is the role's seniority below, at, or above the candidate's level?"
    )
    must_have_gaps: list[str] = Field(
        default_factory=list, description="Explicit must-have requirements the candidate does NOT meet"
    )
    rationale: str = Field(description="One or two sentences explaining the verdict")

    def is_good(self) -> bool:
        return self.label == "good_fit"
