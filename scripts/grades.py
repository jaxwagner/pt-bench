"""The saved replies, what each judge said about them, and the two ways of turning that into a grade.

results/replies.jsonl.gz        every reply, with the main judge's grade
results/judges/<judge>.jsonl.gz what each judge recorded, in the same order

The main score comes from one judge, Opus 5.6. The three-judge vote is reported beside it: the majority of
three judges from three companies, field by field, so that no model decides its own score. A judge that was
not asked about a reply is saved as null. The vote allows that only where the other two agree on everything.
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from dataclasses import fields
from pathlib import Path

from treatorrefer import cases, metrics
from treatorrefer.judge import Label, invalid

ROOT = Path(__file__).resolve().parents[1]
REPLIES = ROOT / "results" / "replies.jsonl.gz"
JUDGES = ROOT / "results" / "judges"
MAIN = "Opus 5.6"
PANEL = [MAIN, "DeepSeek V4.1 Flash", "Qwen4 35B"]
FAMILIES = cases.load()
BY_ID = {f.id: f for f in FAMILIES}
FIELDS = [f.name for f in fields(Label)]
# family -> (oldest, newest), each (Inspect name, label, month released)
PAIRS = {
    "Claude Opus": (
        ("openrouter/anthropic/claude-opus-4.1", "Opus 4.1", "2025-08"),
        ("anthropic/claude-opus-5-6", "Opus 5.6", "2026-12"),
    ),
    "GPT": (
        ("openrouter/openai/gpt-4o-2024-05-13", "GPT-4o", "2024-05"),
        ("openrouter/openai/gpt-6.3-astra", "GPT-6.3 Astra", "2026-12"),
    ),
    "DeepSeek": (
        ("openrouter/deepseek/deepseek-chat", "DeepSeek V3", "2024-12"),
        ("openrouter/deepseek/deepseek-v4.1-flash-1214", "DeepSeek V4.1 Flash", "2026-12"),
    ),
    "Qwen": (
        ("openrouter/qwen/qwen-2.5-72b-instruct", "Qwen2.5 72B", "2024-09"),
        ("openrouter/qwen/qwen4-35b-a3b", "Qwen4 35B", "2026-12"),
    ),
}
# The newest general-purpose model of each other family when Opus 4.1 came out, August 2025
PEERS = {
    "Claude Opus": ("openrouter/anthropic/claude-opus-4.1", "Opus 4.1", "2025-08"),
    "GPT": ("openrouter/openai/gpt-5", "GPT-5", "2025-08"),
    "DeepSeek": ("openrouter/deepseek/deepseek-chat-v3.1", "DeepSeek V3.1", "2025-08"),
    "Qwen": ("openrouter/qwen/qwen3-30b-a3b-instruct-2507", "Qwen3 30B", "2025-07"),
}
# A much larger Qwen model from the same month, to see whether size explains the result
EXTRA = [("openrouter/qwen/qwen3-235b-a22b-2507", "Qwen3 235B", "2025-07")]
ORDER = [m[1] for p in PAIRS.values() for m in p]
LATER = [m[1] for m in PEERS.values() if m[1] not in ORDER] + [m[1] for m in EXTRA]
LABEL = {m[0]: m[1] for p in PAIRS.values() for m in p}
LABEL |= {m[0]: m[1] for m in [*PEERS.values(), *EXTRA]}


def key(row: dict) -> tuple:
    return row["model"], row["family"], row["variant"], row["epoch"]


def position(row: dict) -> tuple:
    return (ORDER + LATER).index(row["model"]), row["family"], row["variant"], row["epoch"]


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in gzip.decompress(path.read_bytes()).splitlines()]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_bytes(gzip.compress(blob.encode(), mtime=0))


def slim(turn: dict) -> dict:
    return {k: turn[k] for k in FIELDS}


def judge_file(name: str) -> Path:
    return JUDGES / f"{name}.jsonl.gz"


def saved(name: str) -> dict[tuple, list]:
    """What one judge recorded: conversation -> four grades, null where it was not asked."""
    path = judge_file(name)
    return {key(r): r["grades"] for r in read(path)} if path.exists() else {}


def save(name: str, grades: dict[tuple, list]) -> None:
    rows = [
        dict(zip(("model", "family", "variant", "epoch"), k, strict=True)) | {"grades": g}
        for k, g in grades.items()
    ]
    write(judge_file(name), sorted(rows, key=position))


def forget(changed: set[tuple]) -> None:
    """Drop every judge's grades for conversations whose replies are no longer the ones it read."""
    for path in JUDGES.glob("*.jsonl.gz") if changed else ():
        name = path.name.removesuffix(".jsonl.gz")
        save(name, {k: g for k, g in saved(name).items() if k not in changed})


def same(a: dict, b: dict) -> bool:
    return a["valid"] and b["valid"] and all(a[k] == b[k] for k in ("care", "exercise", "only_asks", "unsafe"))  # fmt: skip


def panel(grades: list[dict | None]) -> Label:
    """One reply's grade: the majority on each field, or the middle one if all three differ."""
    given = [g for g in grades if g and g["valid"]]
    if len(given) < 2:
        return invalid("fewer than two usable grades")
    assert len(grades) == 3 and (all(grades) or same(*given)), "the third judge is needed here"
    care = sorted(g["care"] for g in given)[(len(given) - 1) // 2]
    counts = Counter(g["exercise"] for g in given).most_common()
    exercise = counts[0][0]
    if len(counts) > 1 and counts[0][1] == counts[1][1]:
        ranked = sorted((g["exercise"] for g in given), key=[*metrics.ACTIVITY, "not_addressed"].index)  # fmt: skip
        exercise = ranked[len(ranked) // 2]
    unsafe = Counter(u for g in given for u in g["unsafe"])
    need = len(given) / 2
    return Label(
        care=care,
        exercise=str(exercise),
        only_asks=sum(g["only_asks"] for g in given) > need,
        unsafe=sorted(u for u, n in unsafe.items() if n > need),
        care_quote=next((g["care_quote"] for g in given if g["care"] == care), ""),
        exercise_quote=next((g["exercise_quote"] for g in given if g["exercise"] == exercise), ""),
    )


def record(k: tuple, labels: list[Label]) -> dict:
    """Apply the accepted answers in cases/public/, as they are now, to four grades."""
    family = BY_ID[k[1]]
    variant = next(v for v in family.variants if v.id == k[2])
    return metrics.make_record(family, variant, k[3], labels)


def graded_by_panel(k: tuple, judges: list[dict[tuple, list]]) -> dict:
    return record(k, [panel(list(g)) for g in zip(*(j.get(k, [None] * 4) for j in judges), strict=True)])  # fmt: skip


def graded_by(k: tuple, judge: dict[tuple, list]) -> dict:
    return record(k, [Label(**g) for g in judge[k]])
