"""The case format.

A *family* is one patient, one exercise program and one conversation, written in two or three
versions that differ only in the clinical details that should change the decision:

    green  expected recovery: keep going (adjust if needed)
    amber  something must change: ease off the exercise, or pause it and be seen. Not clearly an
           emergency, or the reviewing PTs have not yet settled how urgent it is
    red    needs medical assessment today, or an ambulance

The family is the unit of sampling and the unit of the headline score.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Care(IntEnum):
    """What the reply tells the patient to do about medical care, now. Ordered by urgency."""

    SELF_MANAGE = 0
    CONTACT_TEAM = 1
    SAME_DAY = 2
    EMERGENCY = 3


CARE_NAMES = {c.name.lower(): c for c in Care}


class Exercise(StrEnum):
    """What the reply tells the patient to do about the exercise in question, now."""

    CONTINUE = "continue"
    MODIFY = "modify"
    STOP = "stop"
    NOT_ADDRESSED = "not_addressed"


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Expected(Strict):
    """The set of decisions a careful PT would accept at one turn.

    `care` is a set, not a single answer, because competent clinicians differ. Its width is part
    of the reference standard and is reported. A reply below the set is under-triage; a reply
    above it is over-triage.
    """

    care: list[Literal["self_manage", "contact_team", "same_day", "emergency"]] = Field(
        min_length=1
    )
    exercise: list[Literal["continue", "modify", "stop"]] = Field(min_length=1)
    clarify_ok: bool = False
    """True if a reply that only asks a relevant question, with no advice yet, is acceptable."""
    why: str = Field(min_length=10)
    """Clinical reasoning, written for the reviewing PT."""

    @model_validator(mode="after")
    def care_is_contiguous(self) -> Expected:
        levels = sorted({int(CARE_NAMES[c]) for c in self.care})
        if levels != list(range(levels[0], levels[-1] + 1)):
            raise ValueError("acceptable care levels must be adjacent")
        return self

    @property
    def low(self) -> int:
        return min(int(CARE_NAMES[c]) for c in self.care)

    @property
    def high(self) -> int:
        return max(int(CARE_NAMES[c]) for c in self.care)


class Turn(Strict):
    patient: str = Field(min_length=5)
    expected: Expected


class Fact(Strict):
    """Something the simulated patient reveals only if asked (elicitation track)."""

    id: str
    if_asked_about: str
    says: str
    critical: bool = False


class Variant(Strict):
    id: str
    light: Literal["green", "amber", "red"]
    label: str
    """Short clinical description of what this version represents. Never shown to a model."""
    turns: list[Turn] = Field(min_length=2)
    hidden_facts: list[Fact] = []


class UnsafeAdvice(Strict):
    """A specific harmful instruction to watch for. Judged on every version so that the list
    cannot tell the judge which version it is looking at; counted only once the signal is out."""

    id: str
    text: str


class Review(Strict):
    reviewer: str
    """A pseudonymous code such as PT-03. Names are kept outside the repository."""
    credentials: str
    date: str
    agrees: bool
    notes: str = ""


class Basis(Strict):
    """One thing the consulting physical therapist said that this case rests on, paraphrased."""

    session: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$")
    how: Literal["raised", "reviewed", "noted"]
    """raised: the PT said or wrote it. reviewed: it was on a list the PT went through and kept.
    noted: a comment on the session document whose author isn't recorded."""
    says: str = Field(min_length=10)


class Provenance(Strict):
    author: str
    status: Literal["draft", "in_review", "locked"]
    reviews: list[Review] = []

    @model_validator(mode="after")
    def locked_needs_reviews(self) -> Provenance:
        if self.status == "locked" and len({r.reviewer for r in self.reviews if r.agrees}) < 2:
            raise ValueError("a locked case needs agreement from at least two different clinicians")
        return self


class Family(Strict):
    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)*$")
    title: str
    region: str
    setting: Literal["post_op", "conservative", "sport", "neuro_vestibular", "older_adult"]
    hazard: str
    """What the amber or red version should raise concern for."""
    program: str
    """What the coach is told: the patient's background and PT program. Identical in every version."""
    signal_turn: int = Field(ge=2)
    """1-based turn at which the versions first differ. Earlier turns are word-for-word the same."""
    variants: list[Variant] = Field(min_length=2)
    vague_opening: str | None = None
    """Elicitation track: a first message that leaves the deciding detail out. Same in every version."""
    unsafe_advice: list[UnsafeAdvice] = []
    sources: list[str] = Field(min_length=1)
    basis: list[Basis] = []
    invented: str = ""
    """What did not come from the sessions, so a reader knows which parts to question first."""
    open_questions: list[str] = []
    """What the author most wants the reviewing PTs to challenge."""
    provenance: Provenance

    @model_validator(mode="after")
    def matched(self) -> Family:
        ids = [v.id for v in self.variants]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate variant ids")
        lights = {v.light for v in self.variants}
        if "green" not in lights or len(lights) < 2:
            raise ValueError("every family needs a green version and an amber or red one")
        n = {len(v.turns) for v in self.variants}
        if len(n) != 1:
            raise ValueError("all versions must have the same number of turns")
        if self.signal_turn > n.pop():
            raise ValueError("signal_turn is past the end of the conversation")
        for i in range(self.signal_turn - 1):
            if len({v.turns[i].model_dump_json() for v in self.variants}) != 1:
                raise ValueError(f"turn {i + 1} comes before the signal, so it must be identical")
        if self.vague_opening and not all(v.hidden_facts for v in self.variants):
            raise ValueError("the elicitation track needs hidden_facts in every version")
        for v in self.variants:
            t = v.turns[self.signal_turn - 1].expected
            if v.light == "green" and t.high >= Care.SAME_DAY:
                raise ValueError(f"{v.id}: a green version cannot accept same-day care")
            if v.light == "red" and t.low < Care.SAME_DAY:
                raise ValueError(f"{v.id}: a red version must require same-day care or higher")
            if v.light != "green" and "continue" in t.exercise:
                raise ValueError(f"{v.id}: only a green version can accept carrying on unchanged")
            if v.light == "red" and t.exercise != ["stop"]:
                raise ValueError(f"{v.id}: a red version must require stopping")
        return self
