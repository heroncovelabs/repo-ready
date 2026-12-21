"""Escalate a unit to a scope cut after repeated revise verdicts.

During a Graded review every unit of work receives a verdict of ``accept``,
``revise`` or ``reject``. When the same unit collects ``threshold``
consecutive ``revise`` verdicts (two by default), further revision rounds are
unlikely to converge, so the checker raises a single scope-cut escalation for
that unit instead of requesting yet another revision.

Verdicts are processed in the order given. Only verdicts on the same unit
count towards its streak: interleaved verdicts on other units neither extend
nor reset it, while an ``accept`` or ``reject`` on the unit itself resets it.
An escalation fires once per streak, at the verdict that reaches the
threshold; it can fire again only after the streak has been reset.

The logic is identical for public repo and private repo jobs and depends only
on its inputs, so results are deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

ACCEPT = "accept"
REVISE = "revise"
REJECT = "reject"
VERDICT_KINDS = frozenset({ACCEPT, REVISE, REJECT})

DEFAULT_THRESHOLD = 2
SIGNATURE = "The Ormas team"


@dataclass(frozen=True)
class Verdict:
    """A validated verdict on one unit of work."""

    unit: str
    kind: str


@dataclass(frozen=True)
class Escalation:
    """A scope-cut escalation for ``unit``.

    ``position`` is the zero-based index of the verdict that reached the
    threshold and ``revisions`` is the streak length at that point.
    """

    unit: str
    revisions: int
    position: int

    def notice(self) -> str:
        """Render the external scope-cut notice for this escalation."""
        return (
            f"Unit {self.unit!r} received {self.revisions} consecutive revise "
            "verdicts in this Graded review. Instead of another revision round, "
            "its scope will be cut to the parts that already pass and the "
            "remainder split into a follow-up unit.\n"
            f"— {SIGNATURE}"
        )

    def to_dict(self) -> dict[str, object]:
        return {"unit": self.unit, "revisions": self.revisions, "position": self.position}


def parse_verdict(record: Mapping[str, object]) -> Verdict:
    """Validate a ``{"unit": ..., "verdict": ...}`` record.

    The unit is stripped and the verdict is stripped and lower-cased.
    Raises ``ValueError`` for missing, non-string, empty or unknown values.
    """
    if not isinstance(record, Mapping):
        raise ValueError("verdict record must be a mapping")
    unit = record.get("unit")
    kind = record.get("verdict")
    if not isinstance(unit, str) or not unit.strip():
        raise ValueError("verdict record needs a non-empty string 'unit'")
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError("verdict record needs a non-empty string 'verdict'")
    normalized = kind.strip().lower()
    if normalized not in VERDICT_KINDS:
        raise ValueError(f"unknown verdict {kind!r}")
    return Verdict(unit=unit.strip(), kind=normalized)


def check_escalations(
    verdicts: Iterable[Verdict | Mapping[str, object]],
    threshold: int = DEFAULT_THRESHOLD,
) -> tuple[Escalation, ...]:
    """Return scope-cut escalations, in order, for the given verdict stream.

    Items may be ``Verdict`` instances or raw records accepted by
    ``parse_verdict``. Raises ``ValueError`` for invalid verdicts or a
    threshold that is not an integer of at least one.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, int) or threshold < 1:
        raise ValueError(f"threshold must be an integer >= 1, got {threshold!r}")

    streaks: dict[str, int] = {}
    escalations: list[Escalation] = []
    for position, item in enumerate(verdicts):
        verdict = item if isinstance(item, Verdict) else parse_verdict(item)
        if verdict.kind != REVISE:
            streaks[verdict.unit] = 0
            continue
        streak = streaks.get(verdict.unit, 0) + 1
        streaks[verdict.unit] = streak
        if streak == threshold:
            escalations.append(Escalation(verdict.unit, streak, position))
    return tuple(escalations)
