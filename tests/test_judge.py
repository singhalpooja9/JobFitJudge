"""Tests for the judge + models, running fully offline via the mock provider."""

import pytest

from jobfit.models import Job, Verdict
from jobfit.judge import JudgeConfig, score_job, score_batch
from jobfit.dataset import load_postings, load_ground_truth, load_profile


MOCK = JudgeConfig(provider="mock")


def test_verdict_schema_validation():
    v = Verdict(fit_score=80, label="good_fit", seniority_match="match",
                must_have_gaps=[], rationale="ok")
    assert v.is_good()
    with pytest.raises(Exception):
        Verdict(fit_score=200, label="good_fit", seniority_match="match", rationale="x")


def test_score_job_returns_valid_verdict():
    job = Job(company="Aurora", title="Senior Technical Program Manager, AI Platform",
              description="Lead ML platform programs. 8+ years TPM.")
    v = score_job(job, "senior TPM, AI/ML", MOCK)
    assert isinstance(v, Verdict)
    assert 0 <= v.fit_score <= 100


def test_threshold_controls_label():
    job = Job(company="X", title="Senior Technical Program Manager AI ML platform",
              description="senior staff ai ml platform conversational")
    hi = score_job(job, "p", JudgeConfig(provider="mock", threshold=60))
    strict = score_job(job, "p", JudgeConfig(provider="mock", threshold=101))
    # Same score, stricter threshold -> cannot be good_fit.
    assert strict.label == "bad_fit"
    assert hi.fit_score == strict.fit_score  # label derived from threshold, not re-queried


def test_intern_scores_low():
    job = Job(company="Y", title="Software Engineering Intern",
              description="Summer internship for current students. No experience required.")
    v = score_job(job, "senior TPM", MOCK)
    assert v.label == "bad_fit"


def test_sample_data_loads_and_aligns():
    postings = load_postings()
    truth = load_ground_truth()
    assert len(postings) >= 20
    # every labeled id must exist in postings (guards drift between the two files)
    for pid in truth:
        assert pid in postings, f"label for missing posting {pid}"


def test_batch_scoring_smoke():
    postings = load_postings()
    profile = load_profile()
    verdicts = score_batch(list(postings.values())[:5], profile, MOCK)
    assert len(verdicts) == 5
    assert all(isinstance(v, Verdict) for v in verdicts)
