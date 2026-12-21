"""Project how many days remain until a disk fills up.

Pure standard library.  :func:`project_disk_headroom` takes daily samples of
used storage (one sample per day, oldest first, in any consistent unit such
as bytes) and the disk's total capacity in the same unit.  The daily growth
rate is the least-squares slope of usage against day index, so one noisy
sample moves the projection less than a first-to-last difference would.
The same projection serves a public repo or a private repo build host
alike: only the numbers given are used.

The projection is linear from the latest sample:

* ``days_until_full`` is ``(capacity - latest) / growth_per_day`` rounded to
  two decimals, ``0.0`` when the disk is already full, and ``None`` when
  usage is flat or shrinking.
* ``saturation_day`` is the day index (the latest sample is day
  ``len(samples) - 1``) on which usage first reaches capacity, or ``None``.

``status`` is one of :data:`STATUSES`: ``saturated`` when the latest sample
is at or above capacity, ``stable`` when usage is not growing, ``critical``
when the disk fills within ``critical_days``, ``warning`` within
``warning_days`` and ``ok`` otherwise.  Results depend only on the inputs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_CRITICAL_DAYS",
    "DEFAULT_WARNING_DAYS",
    "SIGNATURE",
    "STATUSES",
    "HeadroomProjection",
    "format_projection",
    "project_disk_headroom",
]

#: Projection statuses, most urgent first.
STATUSES = ("saturated", "critical", "warning", "ok", "stable")

#: Days of headroom at or below which the status is ``critical``.
DEFAULT_CRITICAL_DAYS = 7.0
#: Days of headroom at or below which the status is ``warning``.
DEFAULT_WARNING_DAYS = 30.0

#: Sign-off appended to text produced by :func:`format_projection`.
SIGNATURE = "The Ormas team"

_MIN_SAMPLES = 2


@dataclass(frozen=True)
class HeadroomProjection:
    """Outcome of :func:`project_disk_headroom`.

    ``latest_used`` is the newest sample, ``headroom`` the capacity left
    after it (never below zero) and ``growth_per_day`` the fitted daily
    growth, rounded to four decimals (negative when usage shrinks).
    """

    capacity: float
    latest_used: float
    headroom: float
    growth_per_day: float
    days_until_full: float | None
    saturation_day: int | None
    status: str
    samples_used: int

    @property
    def utilisation(self) -> float:
        """Share of capacity in use at the latest sample, as a 0-100 percentage."""
        return round(self.latest_used / self.capacity * 100, 2)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "capacity": self.capacity,
            "latest_used": self.latest_used,
            "headroom": self.headroom,
            "utilisation": self.utilisation,
            "growth_per_day": self.growth_per_day,
            "days_until_full": self.days_until_full,
            "saturation_day": self.saturation_day,
            "status": self.status,
            "samples_used": self.samples_used,
        }


def _check_number(value: object, name: str) -> float:
    """Return ``value`` as a float, rejecting bools, non-numbers and non-finite values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _check_samples(samples: object) -> list[float]:
    if isinstance(samples, (str, bytes, bytearray)) or not isinstance(samples, Sequence):
        raise TypeError("samples must be a sequence of numbers")
    if len(samples) < _MIN_SAMPLES:
        raise ValueError(f"at least {_MIN_SAMPLES} daily samples are needed, got {len(samples)}")
    values: list[float] = []
    for index, sample in enumerate(samples):
        value = _check_number(sample, f"sample {index}")
        if value < 0:
            raise ValueError(f"sample {index} must be non-negative")
        values.append(value)
    return values


def _slope(values: list[float]) -> float:
    """Least-squares slope of ``values`` against their indices ``0..n-1``."""
    count = len(values)
    mean_x = (count - 1) / 2
    mean_y = sum(values) / count
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in enumerate(values))
    denominator = sum((x - mean_x) ** 2 for x in range(count))
    return numerator / denominator


def _status(days: float | None, critical_days: float, warning_days: float) -> str:
    if days is None:
        return "stable"
    if days == 0:
        return "saturated"
    if days <= critical_days:
        return "critical"
    if days <= warning_days:
        return "warning"
    return "ok"


def project_disk_headroom(
    samples: Sequence[float],
    capacity: float,
    *,
    critical_days: float = DEFAULT_CRITICAL_DAYS,
    warning_days: float = DEFAULT_WARNING_DAYS,
) -> HeadroomProjection:
    """Project days until saturation from daily used-storage ``samples``.

    ``samples`` holds at least two non-negative numbers, oldest first, one per
    day; ``capacity`` is the positive disk size in the same unit.
    ``critical_days`` and ``warning_days`` set the status bands, with
    ``0 <= critical_days <= warning_days``.

    Raises:
        TypeError: When ``samples`` is not a sequence or a value is not a
            number (bools are rejected).
        ValueError: When fewer than two samples are given, a value is
            negative or not finite, ``capacity`` is not positive, or the
            status bands are out of order.
    """
    values = _check_samples(samples)
    total = _check_number(capacity, "capacity")
    if total <= 0:
        raise ValueError("capacity must be positive")
    critical = _check_number(critical_days, "critical_days")
    warning = _check_number(warning_days, "warning_days")
    if critical < 0 or warning < critical:
        raise ValueError("status bands must satisfy 0 <= critical_days <= warning_days")

    latest = values[-1]
    headroom = max(0.0, total - latest)
    growth = _slope(values)
    last_day = len(values) - 1
    days: float | None
    if headroom == 0:
        days, saturation_day = 0.0, last_day
    elif growth <= 0:
        days, saturation_day = None, None
    else:
        exact = headroom / growth
        days, saturation_day = round(exact, 2), last_day + math.ceil(exact)
    return HeadroomProjection(
        capacity=total,
        latest_used=latest,
        headroom=headroom,
        growth_per_day=round(growth, 4),
        days_until_full=days,
        saturation_day=saturation_day,
        status=_status(days, critical, warning),
        samples_used=len(values),
    )


def format_projection(projection: HeadroomProjection, *, label: str = "disk") -> str:
    """Render ``projection`` as a short plain-text report signed by :data:`SIGNATURE`."""
    if not isinstance(label, str) or not label.strip():
        raise ValueError("label must be a non-empty string")
    if projection.days_until_full is None:
        outlook = "usage is not growing; no saturation projected"
    else:
        outlook = f"full in {projection.days_until_full:.2f} days (day {projection.saturation_day})"
    return "\n".join(
        [
            f"Disk headroom for {label.strip()}: {projection.status}",
            f"Used {projection.latest_used:g} of {projection.capacity:g} ({projection.utilisation:.2f}%)",
            f"Growth {projection.growth_per_day:g} per day; {outlook}",
            f"-- {SIGNATURE}",
        ]
    )
