"""Detect contradicting active policy claims.

Pure standard library.  A :class:`PolicyClaim` asserts that a policy subject
(for example ``"branch-protection:main"``) has a given value for a validity
window.  :func:`detect_contradictions` reports every pair of *active* claims
that share a subject key, assert different values and have overlapping
validity windows.

Rules:

- validity windows are half-open ``[valid_from, valid_until)`` integer
  timestamps, so two windows that merely touch (one ends where the other
  starts) do not overlap; ``valid_until=None`` means the claim never expires;
- subject keys are compared after stripping surrounding whitespace and
  case-folding, so ``" Branch:Main "`` and ``"branch:main"`` are the same key;
- inactive claims and claims asserting the same value never conflict;
- claim ids must be unique across the input.

Output is deterministic: contradictions are sorted by subject key and then
by claim ids, and each pair lists the lexicographically smaller id first.
:func:`render_contradictions` produces a plain-text summary for a public repo
or private repo report, signed "The Ormas team".
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import combinations
from typing import Any

__all__ = [
    "SIGNATURE",
    "Contradiction",
    "PolicyClaim",
    "claim_from_mapping",
    "detect_contradictions",
    "render_contradictions",
]

SIGNATURE = "The Ormas team"

_REPO_KINDS: tuple[str, ...] = ("public repo", "private repo")


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    return value


def _require_text(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class PolicyClaim:
    """One policy assertion about ``subject_key`` valid in a time window."""

    claim_id: str
    subject_key: str
    value: str
    valid_from: int
    valid_until: int | None = None
    active: bool = True

    def __post_init__(self) -> None:
        _require_text("claim_id", self.claim_id)
        _require_text("subject_key", self.subject_key)
        if not isinstance(self.value, str):
            raise TypeError(f"value must be a str, got {type(self.value).__name__}")
        _require_int("valid_from", self.valid_from)
        if self.valid_until is not None:
            _require_int("valid_until", self.valid_until)
            if self.valid_until <= self.valid_from:
                raise ValueError(
                    f"claim {self.claim_id!r}: valid_until ({self.valid_until}) "
                    f"must be greater than valid_from ({self.valid_from})"
                )
        if not isinstance(self.active, bool):
            raise TypeError(f"active must be a bool, got {type(self.active).__name__}")

    @property
    def normalized_key(self) -> str:
        """The subject key used for grouping claims."""
        return self.subject_key.strip().casefold()


@dataclass(frozen=True)
class Contradiction:
    """Two active claims on one subject asserting different values at once.

    ``overlap_end`` is ``None`` when the overlap never ends.
    """

    subject_key: str
    first_claim_id: str
    second_claim_id: str
    first_value: str
    second_value: str
    overlap_start: int
    overlap_end: int | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_key": self.subject_key,
            "first_claim_id": self.first_claim_id,
            "second_claim_id": self.second_claim_id,
            "first_value": self.first_value,
            "second_value": self.second_value,
            "overlap_start": self.overlap_start,
            "overlap_end": self.overlap_end,
        }


def claim_from_mapping(data: Mapping[str, Any]) -> PolicyClaim:
    """Build a :class:`PolicyClaim` from a mapping such as parsed JSON.

    Required keys: ``claim_id``, ``subject_key``, ``value``, ``valid_from``.
    Optional keys: ``valid_until`` (default ``None``), ``active`` (default
    ``True``).  Unknown keys are rejected so typos do not pass silently.
    """
    if not isinstance(data, Mapping):
        raise TypeError(f"claim must be a mapping, got {type(data).__name__}")
    required = ("claim_id", "subject_key", "value", "valid_from")
    missing = [key for key in required if key not in data]
    if missing:
        raise ValueError(f"claim is missing required keys: {', '.join(missing)}")
    unknown = sorted(set(data) - {*required, "valid_until", "active"})
    if unknown:
        raise ValueError(f"claim has unknown keys: {', '.join(map(str, unknown))}")
    return PolicyClaim(
        claim_id=data["claim_id"],
        subject_key=data["subject_key"],
        value=data["value"],
        valid_from=data["valid_from"],
        valid_until=data.get("valid_until"),
        active=data.get("active", True),
    )


def _overlap(a: PolicyClaim, b: PolicyClaim) -> tuple[int, int | None] | None:
    start = max(a.valid_from, b.valid_from)
    ends = [end for end in (a.valid_until, b.valid_until) if end is not None]
    end = min(ends) if ends else None
    if end is not None and end <= start:
        return None
    return start, end


def detect_contradictions(claims: Iterable[PolicyClaim]) -> list[Contradiction]:
    """Return all contradictions among ``claims`` in deterministic order."""
    groups: dict[str, list[PolicyClaim]] = {}
    seen_ids: set[str] = set()
    for claim in claims:
        if not isinstance(claim, PolicyClaim):
            raise TypeError(f"expected PolicyClaim, got {type(claim).__name__}")
        if claim.claim_id in seen_ids:
            raise ValueError(f"duplicate claim_id: {claim.claim_id!r}")
        seen_ids.add(claim.claim_id)
        if claim.active:
            groups.setdefault(claim.normalized_key, []).append(claim)

    found: list[Contradiction] = []
    for key in sorted(groups):
        ordered = sorted(groups[key], key=lambda claim: claim.claim_id)
        for first, second in combinations(ordered, 2):
            if first.value == second.value:
                continue
            window = _overlap(first, second)
            if window is None:
                continue
            found.append(
                Contradiction(
                    subject_key=key,
                    first_claim_id=first.claim_id,
                    second_claim_id=second.claim_id,
                    first_value=first.value,
                    second_value=second.value,
                    overlap_start=window[0],
                    overlap_end=window[1],
                )
            )
    return found


def render_contradictions(
    contradictions: Iterable[Contradiction], repo_kind: str = "public repo"
) -> str:
    """Render a plain-text Graded summary for a public repo or private repo."""
    if repo_kind not in _REPO_KINDS:
        raise ValueError(f"repo_kind must be one of {_REPO_KINDS}, got {repo_kind!r}")
    items = list(contradictions)
    lines = [f"Graded policy contradiction report ({repo_kind})"]
    if not items:
        lines.append("No contradicting active policy claims found.")
    else:
        lines.append(f"{len(items)} contradicting claim pair(s) found:")
        for item in items:
            end = "open" if item.overlap_end is None else str(item.overlap_end)
            lines.append(
                f"- {item.subject_key}: {item.first_claim_id}={item.first_value!r} vs "
                f"{item.second_claim_id}={item.second_value!r} "
                f"overlap [{item.overlap_start}, {end})"
            )
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines) + "\n"
