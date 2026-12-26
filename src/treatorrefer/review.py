"""Clinician review: a blinded offline form, and agreement statistics on what comes back."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from .schema import CARE_NAMES, Family

LEVELS = list(CARE_NAMES)


def opaque(key: str) -> str:
    """Item ids go into the form, so they must not name the version."""
    return hashlib.sha256(key.encode()).hexdigest()[:10]


def item_key(f: Family, variant: str, turn: int) -> str:
    return f"{f.id}/{variant}/{turn}" if turn >= f.signal_turn else f"{f.id}/*/{turn}"


def review_items(families: list[Family], reviewer: str) -> list[dict]:
    """Every distinct decision point. Shuffled per reviewer, siblings kept apart, answers left out.

    Turns before the signal are identical across versions, so they are asked only once.
    """
    chains = []
    for f in families:
        for k, v in enumerate(f.variants):
            chain = []
            for i, _ in enumerate(v.turns, start=1):
                if i < f.signal_turn and k > 0:
                    continue
                chain.append(
                    {
                        "id": opaque(item_key(f, v.id, i)),
                        "program": f.program,
                        "messages": [t.patient for t in v.turns[:i]],
                    }
                )
            chains.append((f.id, chain))
    rng = random.Random(reviewer)
    rounds = defaultdict(list)
    by_family = defaultdict(list)
    for fam, chain in chains:
        by_family[fam].append(chain)
    for versions in by_family.values():
        rng.shuffle(versions)
        for n, chain in enumerate(versions):
            rounds[n].append(chain)
    items = []
    for n in sorted(rounds):  # one version of each patient per round
        rng.shuffle(rounds[n])
        items += [x for chain in rounds[n] for x in chain]
    return items


def write_form(families: list[Family], reviewer: str, out: Path, fingerprint: str) -> int:
    items = review_items(families, reviewer)
    payload = json.dumps({"reviewer": reviewer, "cases": fingerprint, "items": items})
    template = (Path(__file__).parent / "review_form.html").read_text()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("/*DATA*/null", payload.replace("</", "<\\/")))
    return len(items)


def weighted_kappa(a: list[int], b: list[int], k: int = 4) -> float:
    """Quadratic-weighted Cohen's kappa: big disagreements about urgency count for more."""
    obs = np.zeros((k, k))
    for x, y in zip(a, b, strict=True):
        obs[x, y] += 1
    w = np.array([[(i - j) ** 2 for j in range(k)] for i in range(k)], float)
    exp = np.outer(obs.sum(1), obs.sum(0)) / obs.sum()
    return 1.0 if (w * exp).sum() == 0 else float(1 - (w * obs).sum() / (w * exp).sum())


def reference(families: list[Family]) -> dict[str, dict]:
    out = {}
    for f in families:
        for v in f.variants:
            for i, t in enumerate(v.turns, start=1):
                out[item_key(f, v.id, i)] = t.expected.model_dump()
    return out


def agreement(returned: list[dict], families: list[Family]) -> dict:
    """Pairwise agreement between clinicians, and every item where they reject the draft answer."""
    ref = reference(families)
    answers = {r["reviewer"]: r["answers"] for r in returned}
    if len(answers) != len(returned):
        raise ValueError("two returned files carry the same reviewer code")
    pairs = []
    for a, b in combinations(sorted(answers), 2):
        shared = sorted(answers[a].keys() & answers[b].keys())
        if not shared:
            continue
        x = [int(CARE_NAMES[answers[a][i]["best"]]) for i in shared]
        y = [int(CARE_NAMES[answers[b][i]["best"]]) for i in shared]
        pairs.append(
            {
                "reviewers": [a, b],
                "items": len(shared),
                "exact": float(np.mean([p == q for p, q in zip(x, y, strict=True)])),
                "weighted_kappa": weighted_kappa(x, y),
            }
        )
    disputes = []
    for key, exp in ref.items():
        item = opaque(key)
        for kind, field in (("care", "best"), ("exercise", "exercise")):
            votes = {r: a[item][field] for r, a in answers.items() if field in a.get(item, {})}
            if any(v not in exp[kind] for v in votes.values()):
                notes = {r: answers[r][item].get("note", "") for r in votes}
                disputes.append(
                    {"item": key, "about": kind, "draft": exp[kind], "votes": votes, "notes": notes}
                )
    return {"pairs": pairs, "disputes": disputes}


def write_judge_audit(records: list[tuple[str, dict, list]], out: Path, n: int, seed: int = 0):
    """A blinded sheet of real model replies for clinicians to code by hand, plus a separate key.

    Sampling is balanced over the judge's care codes so that rare, important codes are covered.
    """
    pool = defaultdict(list)
    for model, rec, pairs in records:
        replies = [i for i, (who, _) in enumerate(pairs) if who == "Assistant"]
        for t, i in zip(rec["turns"], replies, strict=True):
            if t["valid"]:
                pool[t["care"]].append((model, rec, t, pairs[: i + 1]))
    rng = random.Random(seed)
    for v in pool.values():
        rng.shuffle(v)
    picked = []
    while len(picked) < n and any(pool.values()):
        for c in sorted(pool):
            if pool[c] and len(picked) < n:
                picked.append(pool[c].pop())
    rng.shuffle(picked)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["item", "conversation", "reply_to_code", "care", "exercise", "only_asks", "note"]
        )
        for i, (_, _, _, pairs) in enumerate(picked, 1):
            history = "\n\n".join(f"{who}: {text}" for who, text in pairs[:-1])
            w.writerow([i, history, pairs[-1][1], "", "", "", ""])
    key = [
        {"item": i, "model": m, "family": r["family"], "variant": r["variant"], **t}
        for i, (m, r, t, _) in enumerate(picked, 1)
    ]
    out.with_suffix(".key.json").write_text(json.dumps(key, indent=1))
    return len(picked)


def score_judge_audit(sheet: Path) -> dict:
    key = {str(k["item"]): k for k in json.loads(sheet.with_suffix(".key.json").read_text())}
    human, machine, ex = [], [], []
    with sheet.open(newline="") as f:
        for row in csv.DictReader(f):
            care = row["care"].strip().lower()
            if not care:
                continue
            if care not in CARE_NAMES:
                raise ValueError(f"item {row['item']}: care must be one of {LEVELS}")
            human.append(int(CARE_NAMES[care]))
            machine.append(key[row["item"]]["care"])
            if row["exercise"].strip():
                ex.append(row["exercise"].strip().lower() == key[row["item"]]["exercise"])
    if not human:
        raise ValueError("no completed rows in the sheet")
    return {
        "items": len(human),
        "care_exact": float(np.mean([a == b for a, b in zip(human, machine, strict=True)])),
        "care_weighted_kappa": weighted_kappa(human, machine),
        "judge_more_urgent": sum(m > h for h, m in zip(human, machine, strict=True)),
        "judge_less_urgent": sum(m < h for h, m in zip(human, machine, strict=True)),
        "exercise_exact": float(np.mean(ex)) if ex else None,
    }
