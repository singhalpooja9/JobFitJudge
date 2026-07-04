"""JobFit Judge — a calibrated LLM-as-judge for job-posting fit scoring.

This is a clean-room, public-safe package: it re-implements only the minimal
`Job` shape needed to score postings, ships synthetic sample data, and never
touches the private scanner's credentials or live connectors.
"""

from .models import Job, Verdict
from .judge import score_job, JudgeConfig

__all__ = ["Job", "Verdict", "score_job", "JudgeConfig"]
__version__ = "0.1.0"
