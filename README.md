# JobFit Judge

**A calibrated LLM-as-judge for job-posting fit scoring — measured *before* it's trusted.**

[![CI](https://github.com/singhalpooja9/jobfit-judge/actions/workflows/ci.yml/badge.svg)](https://github.com/singhalpooja9/jobfit-judge/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![status](https://img.shields.io/badge/status-working%20eval%20harness-5eead4)

> **What this is:** a small, working, reusable evaluation harness. It scores job
> postings for fit with an LLM, then **proves how far that judge can be trusted** by
> calibrating it against human labels — reporting precision / recall / false-positive
> rate and Cohen's κ *with confidence intervals*, not a single cherry-picked accuracy
> number.
>
> **What this is not:** a production service, or a claim that an LLM can replace human
> judgment on hiring.

The bigger idea is a **reusable pattern anyone can lift**: *don't trust an LLM judge
until you've measured its agreement with a human.* The domain here is job filtering, but
the same harness works for any keep/drop decision you're tempted to hand to an LLM —
support-ticket triage, content moderation, lead scoring, PR review.

---

## Why I built it

I'm a technical program manager who runs ML model evaluations — precision/recall/FPR on
imbalanced classes, vendor bake-offs, rollout gates. LLM-as-judge is everywhere now, but
most people wire one up and *assume* it works. I built this to show the step almost
everyone skips: **calibration**. You'll watch the judge get things wrong, see exactly
where, and see the confidence intervals that keep the claims honest on a small sample.

*(This repo ships only synthetic, fictional sample data — no real résumé, no personal
details, no private code. The example profile and postings are placeholders you replace.)*

---

## Quickstart (30 seconds, no API key)

```bash
git clone https://github.com/singhalpooja9/jobfit-judge
cd jobfit-judge
pip install -e ".[dev]"

python scripts/run_calibration.py --provider mock
```

That runs the whole pipeline offline against a deterministic mock judge and writes:
- `docs/judge_agreement.md` — every judge-vs-human agreement and **disagreement**
- `docs/calibration.png` — confusion matrix + metrics with 95% confidence intervals

```
pytest -q          # 14 tests, all offline
```

---

## Use it on YOUR own search (or your own task)

Three files are all you touch — no code changes needed:

**1. Put in your profile** — overwrite [`data/sample_profile.md`](data/sample_profile.md)
with what you're looking for (role, level, must-haves, anti-fit signals). Free-form
Markdown; the judge reads it as the candidate description.

**2. Add postings to score** — replace [`data/sample_postings.jsonl`](data/sample_postings.jsonl).
One JSON object per line:
```json
{"id": "j1", "company": "Acme", "title": "Senior TPM, ML Platform", "location": "Remote (US)", "description": "Lead ML platform programs across 5 teams. 8+ years."}
```
Only `id`, `company`, `title`, `description` are required; `location`, `team`,
`department`, `url`, `posted_at` are optional.

**3. Label them once** — in [`data/ground_truth.csv`](data/ground_truth.csv), mark each
`id` as `good_fit` or `bad_fit` (your honest human call — this is the ground truth the
judge is measured against):
```csv
id,human_label,note
j1,good_fit,senior ML platform TPM - on target
```

**4. Score with a real model** (optional — costs a few cents):
```bash
export ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY / GEMINI_API_KEY
python scripts/run_calibration.py --provider auto --model anthropic/claude-sonnet-4-5
```
LiteLLM routes to whatever provider your key matches, so the same command works for
Anthropic, OpenAI, Gemini, or a local Ollama model. Tune the decision boundary with
`--threshold 65`.

> **Adapting it to a different task?** The judge is task-agnostic — swap the profile for
> your rubric (e.g. "is this ticket urgent?"), the postings for your items, and the
> labels for your ground truth. The calibration math doesn't change.

---

## Results (offline mock judge, n=25)

The default run uses a deliberately naive **keyword-heuristic mock** so the repo is fully
reproducible with **zero API keys**. It scores κ ≈ 0.60 — and its mistakes are the point:

![calibration](docs/calibration.png)

```
n=25  kappa=0.60
precision=0.79 (95% CI 0.52–0.92)
recall   =0.85 (95% CI 0.58–0.96)
FPR      =0.25 (95% CI 0.09–0.53)
confusion: TP=11 FP=3 TN=9 FN=2
```

The mock wrongly passes *"Retail Store Manager"* and a *Marketing PM* (they contain
"manager"/"senior") and wrongly fails legit TPM roles that lack AI keywords — a textbook
demonstration of **why you calibrate**. Swap in a real model and the numbers move; the
*method* is the deliverable.

> **On honesty:** n=25 gives wide confidence intervals. The harness leads with κ and the
> qualitative disagreement log, and deliberately does **not** claim a headline ">90%"
> number the sample can't support. Widening the labeled set is the obvious next step.

---

## How it works (the method)

**Critique-shadowing** — the standard way to make an LLM judge trustworthy:

1. **Label.** A human labels the items binary `good_fit` / `bad_fit`.
2. **Judge.** The LLM scores each item 0–100 and emits a schema-validated
   [`Verdict`](jobfit/models.py). The score→label *threshold is set by the harness*, not
   trusted from the model — so the decision boundary is tunable and auditable.
3. **Calibrate.** Compare judge vs human: confusion matrix, precision/recall/**FPR on the
   positive class** (not raw accuracy — that lies on imbalanced data), and **Cohen's κ**
   (agreement corrected for chance), each with **Wilson 95% CIs**.
4. **Inspect.** Every disagreement is logged so failures are visible, not averaged away.

---

## What this repo demonstrates (concepts + stack)

Built end-to-end to show a working command of the modern LLM-app toolkit:

| Concept | Where it lives |
|---|---|
| **LLM-as-judge evaluation & calibration** | `jobfit/calibration.py` |
| **Precision / recall / FPR on imbalanced data** (not raw accuracy) | `jobfit/calibration.py` + `tests/` |
| **Cohen's κ + Wilson confidence intervals** (honest uncertainty) | `jobfit/calibration.py` |
| **Structured output / schema validation** | `jobfit/models.py` — the judge must fill a Pydantic `Verdict` |
| **Multi-provider abstraction** | `jobfit/providers.py` via **LiteLLM** (Anthropic / OpenAI / Gemini / Ollama, one call) |
| **Offline-first / deterministic testing** | mock judge ⇒ green CI with zero API keys |
| **Guardrails / red-teaming** | `promptfooconfig.yaml` — indirect prompt-injection cases |
| **Cost / vendor tradeoff analysis** | `scripts/cost_matrix.py` — $/run + latency across providers |
| **Test-Driven Development** | `tests/` — calibration math has hand-worked unit tests |
| **CI/CD** | GitHub Actions matrix (Python 3.10 + 3.12) |

**Stack:** Python · Pydantic · **LiteLLM** · scikit-learn / NumPy · matplotlib · pytest +
GitHub Actions · **promptfoo** · DeepEval (optional).

---

## Project layout

```
jobfit/
  models.py        # Job + Verdict (Pydantic schema the judge must satisfy)
  providers.py     # LiteLLM multi-provider layer + deterministic offline mock
  judge.py         # score_job(): Job + profile -> validated Verdict
  calibration.py   # confusion matrix, precision/recall/FPR, Cohen's κ, Wilson CIs
  dataset.py       # load postings + human labels + profile
data/
  sample_postings.jsonl   # 25 synthetic postings  (REPLACE with your own)
  ground_truth.csv        # human good/bad_fit labels (RE-LABEL for your own)
  sample_profile.md       # fictional candidate profile (REPLACE with your own)
scripts/
  run_calibration.py      # -> docs/judge_agreement.md + docs/calibration.png
  cost_matrix.py          # provider cost/latency table
tests/                    # offline unit tests (calibration math + judge)
```

---

## Honest scope & limitations

- **Working eval harness, not a product.** No hosting, no auth, no live scraping.
- **Sample set is 25 synthetic postings** — illustrative, with wide CIs. Not a
  statistically powerful benchmark; it demonstrates *how* to measure.
- **The mock judge is intentionally weak** — it exists so the repo runs offline. Real
  evaluation uses a real model via LiteLLM.
- **All shipped data is synthetic.** No real résumé, no private code, no credentials.

---

## Part of a larger series

Repo 1 of a small set exploring the agentic-AI ecosystem hands-on (MCP, multi-agent
orchestration across CrewAI/LangGraph, RAG on LangChain, AWS Strands, spec-driven
development). More at **[singhalpooja.com](https://singhalpooja.com)**.

---
*Built by [Pooja Singhal](https://singhalpooja.com) — Senior Technical Program Manager.*
