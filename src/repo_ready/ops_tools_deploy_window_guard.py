"""Freeze-window and health-gate checks for a proposed production deployment.

``evaluate_deployment`` decides whether a :class:`DeploymentRequest` may go
ahead, given the active :class:`FreezeWindow` list and the current
:class:`HealthGate` readings.  The checks behave the same for a public repo
and a private repo:

- **Freeze windows** cover the half-open interval ``[start, end)``.  A
  deployment whose own interval ``[scheduled_at, scheduled_at + duration)``
  overlaps a window is blocked, unless the request is an emergency and the
  window allows emergency deployments.
- **Health gates** compare an observed metric against a limit, either
  ``at_most`` (e.g. an error rate) or ``at_least`` (e.g. availability).  A
  failing gate always blocks, emergency or not.  With no gates at all the
  guard fails closed, because health cannot be confirmed.

All datetimes must be timezone-aware so comparisons are unambiguous.  Only the
Python standard library is used and every result is sorted by name, so
identical inputs always yield identical decisions.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TypeVar

__all__ = [
    "APPROVED",
    "AT_LEAST",
    "AT_MOST",
    "BLOCKED",
    "COMPARISONS",
    "DeploymentDecision",
    "DeploymentRequest",
    "FreezeWindow",
    "HealthGate",
    "evaluate_deployment",
]

APPROVED = "approved"
BLOCKED = "blocked"
AT_MOST = "at_most"
AT_LEAST = "at_least"
COMPARISONS: tuple[str, ...] = (AT_MOST, AT_LEAST)


def _check_name(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    if not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _check_aware(value: object, field: str) -> None:
    if not isinstance(value, datetime):
        raise TypeError(f"{field} must be a datetime")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field} must be timezone-aware")


def _check_bool(value: object, field: str) -> None:
    if not isinstance(value, bool):
        raise TypeError(f"{field} must be a bool")


def _check_number(value: object, field: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value):
        raise ValueError(f"{field} must be a finite number")


@dataclass(frozen=True)
class FreezeWindow:
    """A period during which production deployments are frozen."""

    name: str
    start: datetime
    end: datetime
    allow_emergency: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _check_name(self.name, "name"))
        _check_aware(self.start, "start")
        _check_aware(self.end, "end")
        if self.end <= self.start:
            raise ValueError(f"freeze window {self.name!r} must end after it starts")
        _check_bool(self.allow_emergency, "allow_emergency")

    def overlaps(self, start: datetime, end: datetime) -> bool:
        """Return True if ``[start, end)`` intersects this window."""
        return start < self.end and self.start < end


@dataclass(frozen=True)
class HealthGate:
    """A health metric reading and the limit it must respect."""

    name: str
    observed: float
    limit: float
    comparison: str = AT_MOST

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _check_name(self.name, "name"))
        _check_number(self.observed, "observed")
        _check_number(self.limit, "limit")
        if not isinstance(self.comparison, str):
            raise TypeError("comparison must be a string")
        comparison = self.comparison.strip().lower()
        if comparison not in COMPARISONS:
            raise ValueError(
                f"comparison must be one of {', '.join(COMPARISONS)}, got {self.comparison!r}"
            )
        object.__setattr__(self, "comparison", comparison)

    @property
    def passed(self) -> bool:
        if self.comparison == AT_MOST:
            return self.observed <= self.limit
        return self.observed >= self.limit


@dataclass(frozen=True)
class DeploymentRequest:
    """A proposed production deployment."""

    service: str
    scheduled_at: datetime
    duration: timedelta
    emergency: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "service", _check_name(self.service, "service"))
        _check_aware(self.scheduled_at, "scheduled_at")
        if not isinstance(self.duration, timedelta):
            raise TypeError("duration must be a timedelta")
        if self.duration <= timedelta(0):
            raise ValueError("duration must be positive")
        _check_bool(self.emergency, "emergency")

    @property
    def ends_at(self) -> datetime:
        return self.scheduled_at + self.duration


@dataclass(frozen=True)
class DeploymentDecision:
    """Outcome of the freeze-window and health-gate checks."""

    service: str
    verdict: str
    blocking_windows: tuple[str, ...]
    waived_windows: tuple[str, ...]
    failing_gates: tuple[str, ...]
    reasons: tuple[str, ...]

    @property
    def allowed(self) -> bool:
        return self.verdict == APPROVED


_Named = TypeVar("_Named", FreezeWindow, HealthGate)


def _unique_by_name(items: Iterable[object], kind: type[_Named]) -> list[_Named]:
    if isinstance(items, (str, bytes)):
        raise TypeError(f"expected an iterable of {kind.__name__}")
    result: list[_Named] = []
    seen: set[str] = set()
    for item in items:
        if not isinstance(item, kind):
            raise TypeError(f"expected {kind.__name__}, got {type(item).__name__}")
        if item.name in seen:
            raise ValueError(f"duplicate {kind.__name__} name {item.name!r}")
        seen.add(item.name)
        result.append(item)
    return sorted(result, key=lambda item: item.name)


def evaluate_deployment(
    request: DeploymentRequest,
    freeze_windows: Iterable[FreezeWindow],
    health_gates: Iterable[HealthGate],
) -> DeploymentDecision:
    """Decide whether ``request`` may deploy to production.

    Raises ``TypeError`` for wrongly typed inputs and ``ValueError`` for
    duplicate window or gate names.
    """
    if not isinstance(request, DeploymentRequest):
        raise TypeError("request must be a DeploymentRequest")
    windows = _unique_by_name(freeze_windows, FreezeWindow)
    gates = _unique_by_name(health_gates, HealthGate)

    blocking: list[str] = []
    waived: list[str] = []
    reasons: list[str] = []
    for window in windows:
        if not window.overlaps(request.scheduled_at, request.ends_at):
            continue
        if request.emergency and window.allow_emergency:
            waived.append(window.name)
            reasons.append(f"freeze window {window.name!r} waived for emergency deployment")
        else:
            blocking.append(window.name)
            reasons.append(
                f"deployment overlaps freeze window {window.name!r} "
                f"({window.start.isoformat()} to {window.end.isoformat()})"
            )

    failing: list[str] = []
    if not gates:
        reasons.append("no health gates supplied; health cannot be confirmed")
    for gate in gates:
        if gate.passed:
            continue
        failing.append(gate.name)
        bound = "<=" if gate.comparison == AT_MOST else ">="
        reasons.append(
            f"health gate {gate.name!r} failed: observed {gate.observed} "
            f"but must be {bound} {gate.limit}"
        )

    verdict = APPROVED if not blocking and not failing and gates else BLOCKED
    return DeploymentDecision(
        service=request.service,
        verdict=verdict,
        blocking_windows=tuple(blocking),
        waived_windows=tuple(waived),
        failing_gates=tuple(failing),
        reasons=tuple(reasons),
    )
