"""Rank active architectural rules by decayed confidence and override rate.

Inputs
------
:class:`DecisionRule` describes one architectural rule recorded in an
engineering ontology: its identifier, the repository it governs (a
``"public repo"`` or a ``"private repo"``), the confidence assigned when the
decision was made, the day it was decided, how many times the rule was
applied and how many of those applications were overridden, and whether the
rule is still active.

Model
-----
Confidence decays exponentially with a configurable half-life::

    age_days            = as_of_day - decided_day
    decayed_confidence  = confidence * 0.5 ** (age_days / half_life_days)
    override_rate       = overrides / applications     (0 when never applied)
    score               = decayed_confidence * (1 - override_rate)

Only active rules are ranked.  Rules are ordered by score descending, then by
rule identifier ascending so ties are deterministic.  A rule whose score falls
below ``review_threshold`` is flagged for review.  Values are rounded to six
decimal places.  Only the Python standard library is used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

__all__ = [
    "REPO_KINDS",
    "DecisionRule",
    "ScoredRule",
    "decayed_confidence",
    "override_rate",
    "render_ranking_markdown",
    "score_rules",
]

REPO_KINDS = ("public repo", "private repo")
_PLACES = 6


def _check_int(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


@dataclass(frozen=True)
class DecisionRule:
    """One architectural rule and its usage history."""

    rule_id: str
    repo_kind: str
    confidence: float
    decided_day: int
    applications: int = 0
    overrides: int = 0
    active: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.rule_id, str) or not self.rule_id.strip():
            raise ValueError("rule_id must be a non-empty string")
        if self.repo_kind not in REPO_KINDS:
            raise ValueError(f"repo_kind must be one of {REPO_KINDS}, got {self.repo_kind!r}")
        confidence = _check_number("confidence", self.confidence)
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"confidence must be within [0, 1], got {confidence}")
        _check_int("decided_day", self.decided_day)
        _check_int("applications", self.applications)
        _check_int("overrides", self.overrides)
        if self.overrides > self.applications:
            raise ValueError("overrides must not exceed applications")
        if not isinstance(self.active, bool):
            raise TypeError("active must be a bool")


@dataclass(frozen=True)
class ScoredRule:
    """A ranked rule with its decay and override metrics."""

    rank: int
    rule_id: str
    repo_kind: str
    age_days: int
    decayed_confidence: float
    override_rate: float
    score: float
    needs_review: bool


def decayed_confidence(confidence: float, age_days: int, half_life_days: float) -> float:
    """Return ``confidence`` halved once per ``half_life_days`` of age."""
    confidence = _check_number("confidence", confidence)
    if not 0.0 <= confidence <= 1.0:
        raise ValueError(f"confidence must be within [0, 1], got {confidence}")
    _check_int("age_days", age_days)
    half_life = _check_number("half_life_days", half_life_days)
    if half_life <= 0:
        raise ValueError("half_life_days must be positive")
    return confidence * 0.5 ** (age_days / half_life)


def override_rate(applications: int, overrides: int) -> float:
    """Return the fraction of applications that were overridden (0 if never applied)."""
    _check_int("applications", applications)
    _check_int("overrides", overrides)
    if overrides > applications:
        raise ValueError("overrides must not exceed applications")
    if applications == 0:
        return 0.0
    return overrides / applications


def score_rules(
    rules: Iterable[DecisionRule],
    *,
    as_of_day: int,
    half_life_days: float = 180.0,
    review_threshold: float = 0.25,
) -> list[ScoredRule]:
    """Score and rank the active rules in ``rules`` as of ``as_of_day``."""
    _check_int("as_of_day", as_of_day)
    if _check_number("half_life_days", half_life_days) <= 0:
        raise ValueError("half_life_days must be positive")
    threshold = _check_number("review_threshold", review_threshold)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"review_threshold must be within [0, 1], got {threshold}")

    seen: set[str] = set()
    pending: list[tuple[float, str, DecisionRule, int, float, float]] = []
    for rule in rules:
        if not isinstance(rule, DecisionRule):
            raise TypeError(f"expected DecisionRule, got {type(rule).__name__}")
        if rule.rule_id in seen:
            raise ValueError(f"duplicate rule_id: {rule.rule_id!r}")
        seen.add(rule.rule_id)
        if not rule.active:
            continue
        age = as_of_day - rule.decided_day
        if age < 0:
            raise ValueError(f"rule {rule.rule_id!r} is decided after as_of_day")
        decayed = round(decayed_confidence(rule.confidence, age, half_life_days), _PLACES)
        rate = round(override_rate(rule.applications, rule.overrides), _PLACES)
        score = round(decayed * (1.0 - rate), _PLACES)
        pending.append((score, rule.rule_id, rule, age, decayed, rate))

    pending.sort(key=lambda item: (-item[0], item[1]))
    return [
        ScoredRule(
            rank=index,
            rule_id=rule.rule_id,
            repo_kind=rule.repo_kind,
            age_days=age,
            decayed_confidence=decayed,
            override_rate=rate,
            score=score,
            needs_review=score < threshold,
        )
        for index, (score, _, rule, age, decayed, rate) in enumerate(pending, start=1)
    ]


def render_ranking_markdown(scored: Iterable[ScoredRule]) -> str:
    """Render a Graded ranking table as Markdown, signed by The Ormas team."""
    lines = [
        "# Graded architectural rule ranking",
        "",
        "| Rank | Rule | Repo | Age (days) | Decayed confidence | Override rate | Score | Review |",
        "| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in scored:
        lines.append(
            f"| {row.rank} | {row.rule_id} | {row.repo_kind} | {row.age_days} "
            f"| {row.decayed_confidence:.4f} | {row.override_rate:.4f} | {row.score:.4f} "
            f"| {'yes' if row.needs_review else 'no'} |"
        )
    lines.extend(["", "The Ormas team", ""])
    return "\n".join(lines)
