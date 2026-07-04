"""Estimate cost/latency across providers for the judge — a TPM-style build/buy table.

Runs the SAME calibration set through several LiteLLM providers and prints a
markdown table of tokens, $/run, and latency. Uses the offline mock when no key
is set (so it always runs), and clearly labels estimates vs measured.

    python scripts/cost_matrix.py            # mock estimates (CI-safe)
    python scripts/cost_matrix.py --live     # real calls if keys are present
"""

from __future__ import annotations

import argparse
import time

from jobfit.dataset import load_postings, load_ground_truth, load_profile
from jobfit.judge import JudgeConfig, score_job
from jobfit.providers import DEFAULT_MATRIX, use_mock


def _approx_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token) for the cost column when we can't
    read real usage. Labeled as an estimate in the output."""
    return max(1, len(text) // 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="use real providers if keys are set")
    args = ap.parse_args()

    postings = load_postings()
    truth = load_ground_truth()
    profile = load_profile()
    ids = [i for i in postings if i in truth]

    rows = []
    for prov in DEFAULT_MATRIX:
        provider_arg = None if args.live else "mock"
        mock = use_mock(provider_arg)
        in_tok = sum(_approx_tokens(profile + postings[i].text) for i in ids)
        out_tok = len(ids) * 60  # judges emit small JSON
        cost = (in_tok / 1000) * prov.approx_cost_per_1k_in + (out_tok / 1000) * prov.approx_cost_per_1k_out

        t0 = time.monotonic()
        for i in ids:
            score_job(postings[i], profile, JudgeConfig(provider=provider_arg, model=prov.model))
        elapsed = time.monotonic() - t0

        rows.append({
            "name": prov.name, "model": prov.model,
            "cost": cost, "latency_ms": elapsed / len(ids) * 1000,
            "mock": mock,
        })

    measured = "estimated (mock)" if all(r["mock"] for r in rows) else "measured (live)"
    print(f"\n## Provider cost/latency — {measured}\n")
    print(f"| provider | model | est. $/run ({len(ids)} jobs) | latency/job |")
    print("|----------|-------|---------------------------|-------------|")
    for r in rows:
        print(f"| {r['name']} | `{r['model']}` | ${r['cost']:.4f} | {r['latency_ms']:.1f} ms |")
    print("\n> $/run uses ~4 chars/token estimation and illustrative published prices; "
          "swap in real usage numbers from a `--live` run for authoritative figures.")


if __name__ == "__main__":
    main()
