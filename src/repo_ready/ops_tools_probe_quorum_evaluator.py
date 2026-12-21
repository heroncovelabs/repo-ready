"""Quorum verdicts for multi-region synthetic probe results.

A synthetic probe that fails from one vantage region is often a transient
network blip near that region rather than a real outage.  ``evaluate_quorum``
groups :class:`ProbeObservation` records by target, keeps the latest fresh
observation from every region, and only raises an alert when enough regions
agree that the target is failing:

- ``insufficient-data``: fewer than ``min_reporting_regions`` regions have a
  fresh observation, so no verdict can be trusted;
- ``alert``: at least ``min_failing_regions`` regions fail *and* the failing
  share of reporting regions reaches ``min_failing_fraction``;
- ``suppressed``: some regions fail but the quorum is not met, so the alert
  is held back as a single-vantage transient;
- ``healthy``: every reporting region passes.

Observations older than ``max_age_s`` (relative to ``now``) are ignored and
listed as stale.  When one region reports twice at the same timestamp the
failure wins, so the outcome never depends on input order.  Only the Python
standard library is used and all output is sorted, so identical inputs
always yield identical reports.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ALERT",
    "HEALTHY",
    "INSUFFICIENT_DATA",
    "SUPPRESSED",
    "VERDICTS",
    "ProbeObservation",
    "QuorumPolicy",
    "QuorumReport",
    "TargetVerdict",
    "evaluate_quorum",
]

HEALTHY = "healthy"
SUPPRESSED = "suppressed"
ALERT = "alert"
INSUFFICIENT_DATA = "insufficient-data"
VERDICTS: tuple[str, ...] = (HEALTHY, SUPPRESSED, ALERT, INSUFFICIENT_DATA)


def _check_name(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{field} must be a string")
    name = value.strip()
    if not name:
        raise ValueError(f"{field} must be a non-empty string")
    return name


def _check_number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite non-negative number")
    return value


@dataclass(frozen=True)
class ProbeObservation:
    """One synthetic probe run against ``target`` from vantage ``region``.

    ``target`` and ``region`` are stripped of surrounding whitespace; region
    names are also lower-cased so ``EU-West`` and ``eu-west`` are one vantage.
    ``observed_at`` is a non-negative timestamp in seconds.
    """

    target: str
    region: str
    success: bool
    observed_at: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "target", _check_name(self.target, "target"))
        object.__setattr__(self, "region", _check_name(self.region, "region").lower())
        if not isinstance(self.success, bool):
            raise TypeError("success must be a bool")
        _check_number(self.observed_at, "observed_at")


@dataclass(frozen=True)
class QuorumPolicy:
    """Thresholds deciding when failing regions add up to a real alert."""

    min_failing_regions: int = 2
    min_failing_fraction: float = 0.5
    min_reporting_regions: int = 2
    max_age_s: float = 300.0

    def __post_init__(self) -> None:
        for field in ("min_failing_regions", "min_reporting_regions"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{field} must be an int")
            if value < 1:
                raise ValueError(f"{field} must be at least 1")
        if self.min_failing_regions > self.min_reporting_regions:
            raise ValueError("min_failing_regions must not exceed min_reporting_regions")
        fraction = _check_number(self.min_failing_fraction, "min_failing_fraction")
        if not 0 < fraction <= 1:
            raise ValueError("min_failing_fraction must be in (0, 1]")
        if _check_number(self.max_age_s, "max_age_s") == 0:
            raise ValueError("max_age_s must be positive")


@dataclass(frozen=True)
class TargetVerdict:
    """Quorum verdict for one target and the regions behind it."""

    target: str
    verdict: str
    failing_regions: tuple[str, ...]
    passing_regions: tuple[str, ...]
    stale_regions: tuple[str, ...]
    reason: str

    @property
    def reporting_regions(self) -> int:
        return len(self.failing_regions) + len(self.passing_regions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "verdict": self.verdict,
            "failing_regions": list(self.failing_regions),
            "passing_regions": list(self.passing_regions),
            "stale_regions": list(self.stale_regions),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class QuorumReport:
    """Verdicts for every observed target, sorted by target name."""

    targets: tuple[TargetVerdict, ...]

    def by_verdict(self, verdict: str) -> tuple[TargetVerdict, ...]:
        if verdict not in VERDICTS:
            raise ValueError(f"verdict must be one of {', '.join(VERDICTS)}, got {verdict!r}")
        return tuple(item for item in self.targets if item.verdict == verdict)

    @property
    def alerts(self) -> tuple[TargetVerdict, ...]:
        return self.by_verdict(ALERT)

    @property
    def suppressed(self) -> tuple[TargetVerdict, ...]:
        return self.by_verdict(SUPPRESSED)

    def to_dict(self) -> dict[str, Any]:
        counts = {verdict: len(self.by_verdict(verdict)) for verdict in VERDICTS}
        return {"counts": counts, "targets": [item.to_dict() for item in self.targets]}


def _judge(
    target: str,
    failing: tuple[str, ...],
    passing: tuple[str, ...],
    stale: tuple[str, ...],
    policy: QuorumPolicy,
) -> TargetVerdict:
    reporting = len(failing) + len(passing)
    if reporting < policy.min_reporting_regions:
        verdict = INSUFFICIENT_DATA
        reason = f"{reporting} fresh region(s) reporting, need at least {policy.min_reporting_regions}"
    elif not failing:
        verdict = HEALTHY
        reason = f"all {reporting} reporting region(s) pass"
    elif len(failing) >= policy.min_failing_regions and len(failing) / reporting >= policy.min_failing_fraction:
        verdict = ALERT
        reason = f"{len(failing)} of {reporting} region(s) failing meets quorum"
    else:
        verdict = SUPPRESSED
        reason = (
            f"{len(failing)} of {reporting} region(s) failing is below quorum "
            f"({policy.min_failing_regions} region(s), {policy.min_failing_fraction:.0%} share)"
        )
    return TargetVerdict(target, verdict, failing, passing, stale, reason)


def evaluate_quorum(
    observations: Iterable[ProbeObservation],
    now: float,
    policy: QuorumPolicy | None = None,
) -> QuorumReport:
    """Fold probe observations into one quorum verdict per target.

    ``now`` is the evaluation time in the same units as ``observed_at``;
    observations from the future are rejected because they indicate clock
    skew that would otherwise hide stale data.
    """
    now = _check_number(now, "now")
    policy = QuorumPolicy() if policy is None else policy
    if not isinstance(policy, QuorumPolicy):
        raise TypeError("policy must be a QuorumPolicy")

    # Latest observation per (target, region); a failure beats a pass on ties.
    latest: dict[str, dict[str, ProbeObservation]] = {}
    for observation in observations:
        if not isinstance(observation, ProbeObservation):
            raise TypeError("observations must be ProbeObservation instances")
        if observation.observed_at > now:
            raise ValueError(
                f"observation for {observation.target!r} from {observation.region!r} "
                f"is later than now ({observation.observed_at} > {now})"
            )
        regions = latest.setdefault(observation.target, {})
        current = regions.get(observation.region)
        if current is None or (observation.observed_at, not observation.success) > (
            current.observed_at,
            not current.success,
        ):
            regions[observation.region] = observation

    verdicts = []
    for target in sorted(latest):
        failing: list[str] = []
        passing: list[str] = []
        stale: list[str] = []
        for region, observation in sorted(latest[target].items()):
            if now - observation.observed_at > policy.max_age_s:
                stale.append(region)
            elif observation.success:
                passing.append(region)
            else:
                failing.append(region)
        verdicts.append(_judge(target, tuple(failing), tuple(passing), tuple(stale), policy))
    return QuorumReport(tuple(verdicts))
