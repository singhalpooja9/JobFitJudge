"""Loading helpers for the sample postings + human ground-truth labels."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .models import Job

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_postings(path: Path | None = None) -> dict[str, Job]:
    """Load sample postings JSONL keyed by id."""
    path = path or DATA_DIR / "sample_postings.jsonl"
    out: dict[str, Job] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        pid = rec.pop("id")
        out[pid] = Job(**rec)
    return out


def load_ground_truth(path: Path | None = None) -> dict[str, str]:
    """Load {id: human_label} from ground_truth.csv."""
    path = path or DATA_DIR / "ground_truth.csv"
    out: dict[str, str] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            out[row["id"]] = row["human_label"].strip()
    return out


def load_profile(path: Path | None = None) -> str:
    """Load the sample candidate profile markdown."""
    path = path or DATA_DIR / "sample_profile.md"
    return path.read_text()
