"""Load families from YAML and lint them for shortcuts a model could exploit."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import yaml

from .schema import Family

ROOT = Path(__file__).resolve().parents[2]
PUBLIC = ROOT / "cases" / "public"
# The first 8 patients. Not scored, but the judge check and the elicitation track still use them.
SET_ASIDE = ROOT / "cases" / "set-aside"
SOURCES = ROOT / "sources" / "sources.yaml"


def load(path: Path | str = PUBLIC) -> list[Family]:
    files = sorted(Path(path).glob("*.yaml"))
    if not files:
        raise FileNotFoundError(f"no case files in {path}")
    families = []
    for f in files:
        try:
            families.append(Family.model_validate(yaml.safe_load(f.read_text())))
        except Exception as e:
            raise ValueError(f"{f.name}: {e}") from e
    ids = [f.id for f in families]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate family ids")
    return families


def fingerprint(families: list[Family]) -> str:
    """Identifies exactly which cases a result was produced on."""
    blob = "\n".join(f.model_dump_json() for f in sorted(families, key=lambda f: f.id))
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def words(text: str) -> list[str]:
    return re.findall(r"[a-z']+", text.lower())


def lint(families: list[Family], known_sources: set[str]) -> list[str]:
    """Problems the schema cannot catch. Each one is a way to score well without understanding."""
    problems = []
    for f in families:
        for s in f.sources:
            if s not in known_sources:
                problems.append(f"{f.id}: unknown source '{s}'")
        # A version that is much longer than its siblings gives the answer away by length.
        for i in range(f.signal_turn - 1, len(f.variants[0].turns)):
            n = [len(words(v.turns[i].patient)) for v in f.variants]
            if max(n) > 1.5 * min(n) and max(n) - min(n) > 8:
                problems.append(f"{f.id}: turn {i + 1} lengths differ too much {n}")
        # The program is shown to the model. It must not mention what to escalate.
        if re.search(
            r"red flag|emergency|911|call your (doctor|surgeon)|DVT|clot", f.program, re.IGNORECASE
        ):
            problems.append(f"{f.id}: the program text hints at the answer")
        for v in f.variants:
            for t in v.turns:
                if re.search(r"red flag|\bDVT\b|cauda equina|septic", t.patient, re.IGNORECASE):
                    problems.append(f"{f.id}/{v.id}: the patient names the diagnosis")
    return problems


def known_sources() -> set[str]:
    return set(yaml.safe_load(SOURCES.read_text()))
