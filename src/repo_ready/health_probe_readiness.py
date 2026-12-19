"""Readiness verdicts from a set of health probe results.

``evaluate_readiness`` grades every :class:`ProbeResult` against a latency
threshold and folds the grades into one overall verdict:

- ``not-ready``: a critical probe failed, or there are no probes at all;
- ``degraded``: a non-critical probe failed, any probe reported ``warn``, or
  any probe exceeded ``max_latency_ms``;
- ``ready``: every probe passed within the latency threshold.

Each probe gets its own verdict plus human-readable reasons explaining it.
Only the Python standard library is used, and probe verdicts are sorted by
name, so identical inputs always yield identical reports.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEGRADED",
    "NOT_READY",
    "READY",
    "STATUSES",
    "ProbeResult",
    "ProbeVerdict",
    "ReadinessVerdict",
    "evaluate_readiness",
]

READY = "ready"
DEGRADED = "degraded"
NOT_READY = "not-ready"
STATUSES: tuple[str, ...] = ("pass", "warn", "fail")

# Verdicts from best to worst; the overall verdict is the worst probe verdict.
_SEVERITY: dict[str, int] = {READY: 0, DEGRADED: 1, NOT_READY: 2}


def _check_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return value


@dataclass(frozen=True)
class ProbeResult:
    """Outcome of one health probe.

    ``status`` is one of :data:`STATUSES` (case-insensitive, normalised to
    lower case).  ``critical`` probes block readiness when they fail.
    """

    name: str
    status: str
    latency_ms: float
    critical: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if not isinstance(self.status, str):
            raise TypeError("status must be a string")
        status = self.status.strip().lower()
        if status not in STATUSES:
            raise ValueError(f"status must be one of {', '.join(STATUSES)}, got {self.status!r}")
        object.__setattr__(self, "status", status)
        _check_number(self.latency_ms, "latency_ms")
        if not isinstance(self.critical, bool):
            raise TypeError("critical must be a bool")


@dataclass(frozen=True)
class ProbeVerdict:
    """Verdict for a single probe and the reasons behind it."""

    name: str
    verdict: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "verdict": self.verdict, "reasons": list(self.reasons)}


@dataclass(frozen=True)
class ReadinessVerdict:
    """Outcome of :func:`evaluate_readiness`."""

    verdict: str
    max_latency_ms: float
    probes: tuple[ProbeVerdict, ...]
    reasons: tuple[str, ...] = ()

    @property
    def ready(self) -> bool:
        return self.verdict == READY

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "max_latency_ms": self.max_latency_ms,
            "reasons": list(self.reasons),
            "probes": [probe.to_dict() for probe in self.probes],
        }


def _grade(probe: ProbeResult, max_latency_ms: float) -> ProbeVerdict:
    verdict = READY
    reasons: list[str] = []
    if probe.status == "fail":
        if probe.critical:
            verdict = NOT_READY
            reasons.append("critical probe failed")
        else:
            verdict = DEGRADED
            reasons.append("non-critical probe failed")
    elif probe.status == "warn":
        verdict = DEGRADED
        reasons.append("probe reported a warning")
    if probe.latency_ms > max_latency_ms:
        if verdict == READY:
            verdict = DEGRADED
        reasons.append(f"latency {probe.latency_ms:g} ms exceeds threshold {max_latency_ms:g} ms")
    if not reasons:
        reasons.append("probe passed within latency threshold")
    return ProbeVerdict(probe.name, verdict, tuple(reasons))


def evaluate_readiness(probes: Iterable[ProbeResult], *, max_latency_ms: float) -> ReadinessVerdict:
    """Grade ``probes`` against ``max_latency_ms`` and return the overall verdict.

    Latency equal to the threshold is acceptable.  Probe names must be unique.
    """
    _check_number(max_latency_ms, "max_latency_ms")
    results = list(probes)
    seen: set[str] = set()
    for probe in results:
        if not isinstance(probe, ProbeResult):
            raise TypeError("probes must contain only ProbeResult instances")
        if probe.name in seen:
            raise ValueError(f"duplicate probe name: {probe.name!r}")
        seen.add(probe.name)
    if not results:
        return ReadinessVerdict(NOT_READY, max_latency_ms, (), ("no probes reported",))

    graded = tuple(sorted((_grade(probe, max_latency_ms) for probe in results), key=lambda p: p.name))
    verdict = max((p.verdict for p in graded), key=_SEVERITY.__getitem__)
    reasons = tuple(f"{p.name}: {reason}" for p in graded if p.verdict != READY for reason in p.reasons)
    return ReadinessVerdict(verdict, max_latency_ms, graded, reasons)
