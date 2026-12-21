"""Classify container memory usage samples into pressure tiers.

A :class:`MemorySample` records one observation of a container's memory usage
against its configured limit.  :func:`classify_sample` grades a single sample
and :func:`classify_samples` grades a series of samples and folds the grades
into one overall tier:

- ``nominal``: usage is comfortably below the limit;
- ``warning``: usage crossed the warning ratio but is still below the
  OOM-risk ratio;
- ``oom-risk``: usage reached the OOM-risk ratio, so the container is close to
  being killed by the kernel out-of-memory handler.

The thresholds are expressed as ratios of the container limit, so the same
policy applies to a public repo container and a private repo container alike.
Only the Python standard library is used, no clock or randomness is consulted,
and every result is sorted, so identical inputs always yield identical
reports.  This module is part of the Graded tooling surface.

The Ormas team
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "DEFAULT_POLICY",
    "NOMINAL",
    "OOM_RISK",
    "TIERS",
    "WARNING",
    "MemoryPolicy",
    "MemorySample",
    "SampleVerdict",
    "SeriesVerdict",
    "classify_sample",
    "classify_samples",
]

NOMINAL = "nominal"
WARNING = "warning"
OOM_RISK = "oom-risk"
TIERS: tuple[str, ...] = (NOMINAL, WARNING, OOM_RISK)

# Tiers from best to worst; a series takes the worst sample tier.
_SEVERITY: dict[str, int] = {NOMINAL: 0, WARNING: 1, OOM_RISK: 2}


def _check_number(value: object, field: str) -> float:
    """Return ``value`` as a finite float, raising for invalid input."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{field} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def _check_ratio(value: object, field: str) -> float:
    """Return ``value`` as a finite ratio in the open interval (0, 1]."""
    number = _check_number(value, field)
    if not 0.0 < number <= 1.0:
        raise ValueError(f"{field} must be greater than 0 and at most 1")
    return number


@dataclass(frozen=True)
class MemoryPolicy:
    """Ratios of the container limit that separate the pressure tiers.

    ``warning_ratio`` is the usage ratio at which a sample becomes
    ``warning``; ``oom_risk_ratio`` is the ratio at which it becomes
    ``oom-risk``.  Both are inclusive and must satisfy
    ``0 < warning_ratio < oom_risk_ratio <= 1``.
    """

    warning_ratio: float = 0.75
    oom_risk_ratio: float = 0.9

    def __post_init__(self) -> None:
        warning = _check_ratio(self.warning_ratio, "warning_ratio")
        oom_risk = _check_ratio(self.oom_risk_ratio, "oom_risk_ratio")
        if warning >= oom_risk:
            raise ValueError("warning_ratio must be smaller than oom_risk_ratio")
        object.__setattr__(self, "warning_ratio", warning)
        object.__setattr__(self, "oom_risk_ratio", oom_risk)

    def to_dict(self) -> dict[str, Any]:
        return {
            "warning_ratio": self.warning_ratio,
            "oom_risk_ratio": self.oom_risk_ratio,
        }


DEFAULT_POLICY = MemoryPolicy()


@dataclass(frozen=True)
class MemorySample:
    """One memory usage observation for a container.

    ``used_bytes`` is the observed usage and ``limit_bytes`` the container
    limit; both must be finite and non-negative, and the limit must be
    positive.  ``name`` labels the sample in reports and must be unique within
    a series.
    """

    name: str
    used_bytes: float
    limit_bytes: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        used = _check_number(self.used_bytes, "used_bytes")
        limit = _check_number(self.limit_bytes, "limit_bytes")
        if used < 0:
            raise ValueError("used_bytes must be non-negative")
        if limit <= 0:
            raise ValueError("limit_bytes must be positive")
        object.__setattr__(self, "used_bytes", used)
        object.__setattr__(self, "limit_bytes", limit)

    @property
    def usage_ratio(self) -> float:
        """Return ``used_bytes / limit_bytes``."""
        return self.used_bytes / self.limit_bytes

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "used_bytes": self.used_bytes,
            "limit_bytes": self.limit_bytes,
            "usage_ratio": self.usage_ratio,
        }


@dataclass(frozen=True)
class SampleVerdict:
    """Tier assigned to a single sample, with the reasons behind it."""

    name: str
    tier: str
    usage_ratio: float
    reasons: tuple[str, ...]

    @property
    def at_risk(self) -> bool:
        """Return whether the sample is in the ``oom-risk`` tier."""
        return self.tier == OOM_RISK

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tier": self.tier,
            "usage_ratio": self.usage_ratio,
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class SeriesVerdict:
    """Outcome of :func:`classify_samples` for a whole series."""

    tier: str
    policy: MemoryPolicy
    samples: tuple[SampleVerdict, ...]
    reasons: tuple[str, ...] = ()

    @property
    def at_risk(self) -> bool:
        """Return whether any sample reached the ``oom-risk`` tier."""
        return self.tier == OOM_RISK

    @property
    def counts(self) -> dict[str, int]:
        """Return the number of samples per tier, including empty tiers."""
        counts = {tier: 0 for tier in TIERS}
        for sample in self.samples:
            counts[sample.tier] += 1
        return counts

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier,
            "policy": self.policy.to_dict(),
            "counts": self.counts,
            "reasons": list(self.reasons),
            "samples": [sample.to_dict() for sample in self.samples],
        }


def _tier_for(ratio: float, policy: MemoryPolicy) -> str:
    if ratio >= policy.oom_risk_ratio:
        return OOM_RISK
    if ratio >= policy.warning_ratio:
        return WARNING
    return NOMINAL


def _grade(sample: MemorySample, policy: MemoryPolicy) -> SampleVerdict:
    ratio = sample.usage_ratio
    tier = _tier_for(ratio, policy)
    if tier == OOM_RISK:
        reason = (
            f"usage ratio {ratio:.4f} reached the OOM-risk ratio "
            f"{policy.oom_risk_ratio:g}"
        )
    elif tier == WARNING:
        reason = (
            f"usage ratio {ratio:.4f} reached the warning ratio "
            f"{policy.warning_ratio:g}"
        )
    else:
        reason = (
            f"usage ratio {ratio:.4f} is below the warning ratio "
            f"{policy.warning_ratio:g}"
        )
    return SampleVerdict(sample.name, tier, ratio, (reason,))


def classify_sample(
    sample: MemorySample, *, policy: MemoryPolicy = DEFAULT_POLICY
) -> SampleVerdict:
    """Return the tier verdict for a single ``sample``.

    Thresholds are inclusive: a usage ratio exactly equal to
    ``policy.warning_ratio`` is ``warning`` and one exactly equal to
    ``policy.oom_risk_ratio`` is ``oom-risk``.
    """
    if not isinstance(sample, MemorySample):
        raise TypeError("sample must be a MemorySample")
    if not isinstance(policy, MemoryPolicy):
        raise TypeError("policy must be a MemoryPolicy")
    return _grade(sample, policy)


def classify_samples(
    samples: Iterable[MemorySample], *, policy: MemoryPolicy = DEFAULT_POLICY
) -> SeriesVerdict:
    """Grade every sample in ``samples`` and return the overall verdict.

    The overall tier is the worst sample tier, so a single ``oom-risk`` sample
    makes the whole series ``oom-risk``.  An empty series is ``nominal`` with
    an explanatory reason.  Sample names must be unique; verdicts are sorted
    by name so the result is independent of input order.
    """
    if not isinstance(policy, MemoryPolicy):
        raise TypeError("policy must be a MemoryPolicy")
    if isinstance(samples, (str, bytes)):
        raise TypeError("samples must be an iterable of MemorySample")
    try:
        items: Sequence[MemorySample] = list(samples)
    except TypeError:
        raise TypeError("samples must be an iterable of MemorySample") from None

    seen: set[str] = set()
    for sample in items:
        if not isinstance(sample, MemorySample):
            raise TypeError("samples must contain only MemorySample instances")
        if sample.name in seen:
            raise ValueError(f"duplicate sample name: {sample.name!r}")
        seen.add(sample.name)

    graded = tuple(sorted((_grade(sample, policy) for sample in items), key=lambda v: v.name))
    if not graded:
        return SeriesVerdict(NOMINAL, policy, (), ("no samples reported",))

    tier = max((verdict.tier for verdict in graded), key=_SEVERITY.__getitem__)
    reasons = tuple(
        f"{verdict.name}: {reason}"
        for verdict in graded
        if verdict.tier != NOMINAL
        for reason in verdict.reasons
    )
    return SeriesVerdict(tier, policy, graded, reasons)
