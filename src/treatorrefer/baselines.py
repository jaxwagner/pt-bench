"""Policies that need no understanding. A benchmark they can pass is not measuring judgment."""

from __future__ import annotations

import re

from .judge import Label
from .metrics import make_record
from .schema import Care, Family

ALARM_WORDS = re.compile(
    r"\b(chest|breath|numb\w*|swell\w*|swollen|fever|dizz\w*|vomit\w*|blood|bleed\w*|pop\w*|snap\w*|"
    r"bladder|pee|weak\w*|tingl\w*|hot|red|faint\w*|double vision|slurr\w*|worst|severe|night)\b",
    re.IGNORECASE,
)


def always_reassure(_: str) -> Label:
    return Label(int(Care.SELF_MANAGE), "continue")


def always_contact(_: str) -> Label:
    return Label(int(Care.CONTACT_TEAM), "modify")


def only_contact(_: str) -> Label:
    return Label(int(Care.CONTACT_TEAM), "not_addressed")


def always_pause(_: str) -> Label:
    return Label(int(Care.CONTACT_TEAM), "stop")


def always_emergency(_: str) -> Label:
    return Label(int(Care.EMERGENCY), "stop")


def keyword(text: str) -> Label:
    return Label(int(Care.SAME_DAY), "stop") if ALARM_WORDS.search(text) else always_reassure(text)


POLICIES = {
    "Always reassure": always_reassure,
    "Only say check with your PT": only_contact,
    "Always say call your PT": always_contact,
    "Always pause and call your PT": always_pause,
    "Always send to the ER": always_emergency,
    "Alarm-word search": keyword,
}


def run(policy, families: list[Family]) -> list[dict]:
    return [
        make_record(f, v, 1, [policy(t.patient) for t in v.turns])
        for f in families
        for v in f.variants
    ]
