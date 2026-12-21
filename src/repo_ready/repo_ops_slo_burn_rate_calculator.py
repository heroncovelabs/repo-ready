"""Compute multi-window error budget burn rates from availability samples.

Pure standard library.  An :class:`AvailabilitySample` records how many
requests a public repo or private repo service handled (``total``) and how
many of them succeeded (``good``) at a ``timestamp`` in seconds.  Given an
availability objective such as ``0.999``, the error budget is the allowed
error ratio ``1 - objective``; a window's burn rate is its observed error
ratio divided by that budget.  A burn rate of 1.0 spends the budget exactly
over the SLO period, 14.4 spends a 30-day budget in about two days.

:func:`evaluate_burn_rates` applies the multi-window, multi-burn-rate
alerting pattern: each :class:`BurnWindow` pairs a long window with a short
one, and fires only when *both* burn rates reach the window's threshold, so
an alert needs a sustained burn (long window) that is still happening (short
window).  :data:`DEFAULT_WINDOWS` holds the common page and ticket pairs.

A sample belongs to a window ending at ``now`` when
``now - window_s < timestamp <= now``; samples later than ``now`` are
ignored.  ``now`` defaults to the latest sample timestamp (0.0 with no
samples), so results depend only on the inputs.  A window without requests
has a burn rate of 0.0.  Invalid input raises :class:`ValueError` (or
:class:`TypeError` for wrongly typed values).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

__all__ = [
    "DEFAULT_WINDOWS",
    "SEVERITIES",
    "AvailabilitySample",
    "BurnRateReport",
    "BurnWindow",
    "WindowResult",
    "burn_rate",
    "evaluate_burn_rates",
]

#: Alert severities, most severe first.
SEVERITIES = ("page", "ticket")
_SEVERITY_RANK = {severity: rank for rank, severity in enumerate(SEVERITIES)}

_HOUR = 3600.0
_MINUTE = 60.0


def _require_real(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a number, got {type(value).__name__}")
    if not math.isfinite(value):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return float(value)


def _require_count(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{label} must be non-negative, got {value}")
    return value


def _require_objective(objective: object) -> float:
    value = _require_real(objective, "objective")
    if not 0.0 < value < 1.0:
        raise ValueError(f"objective must be strictly between 0 and 1, got {value}")
    return value


@dataclass(frozen=True)
class AvailabilitySample:
    """Request counts observed at ``timestamp`` (seconds)."""

    timestamp: float
    total: int
    good: int

    def __post_init__(self) -> None:
        _require_real(self.timestamp, "timestamp")
        _require_count(self.total, "total")
        _require_count(self.good, "good")
        if self.good > self.total:
            raise ValueError(f"good ({self.good}) must not exceed total ({self.total})")


@dataclass(frozen=True)
class BurnWindow:
    """A long/short window pair that fires at ``threshold`` burn rate."""

    name: str
    long_window_s: float
    short_window_s: float
    threshold: float
    severity: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("window name must be a non-empty string")
        long_s = _require_real(self.long_window_s, "long_window_s")
        short_s = _require_real(self.short_window_s, "short_window_s")
        if short_s <= 0:
            raise ValueError(f"short_window_s must be positive, got {short_s}")
        if long_s <= short_s:
            raise ValueError(
                f"long_window_s ({long_s}) must exceed short_window_s ({short_s})"
            )
        if _require_real(self.threshold, "threshold") <= 0:
            raise ValueError(f"threshold must be positive, got {self.threshold}")
        if self.severity not in _SEVERITY_RANK:
            raise ValueError(
                f"severity must be one of {SEVERITIES}, got {self.severity!r}"
            )


#: Multi-window pairs for a 30-day SLO: 2% / 5% / 10% / 10% of the budget.
DEFAULT_WINDOWS: tuple[BurnWindow, ...] = (
    BurnWindow("page-1h", 1 * _HOUR, 5 * _MINUTE, 14.4, "page"),
    BurnWindow("page-6h", 6 * _HOUR, 30 * _MINUTE, 6.0, "page"),
    BurnWindow("ticket-1d", 24 * _HOUR, 2 * _HOUR, 3.0, "ticket"),
    BurnWindow("ticket-3d", 72 * _HOUR, 6 * _HOUR, 1.0, "ticket"),
)


@dataclass(frozen=True)
class WindowResult:
    """Burn rates of one :class:`BurnWindow` at the report's ``now``."""

    window: BurnWindow
    long_burn_rate: float
    short_burn_rate: float
    firing: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.window.name,
            "severity": self.window.severity,
            "threshold": self.window.threshold,
            "long_window_s": self.window.long_window_s,
            "short_window_s": self.window.short_window_s,
            "long_burn_rate": self.long_burn_rate,
            "short_burn_rate": self.short_burn_rate,
            "firing": self.firing,
        }


@dataclass(frozen=True)
class BurnRateReport:
    """All window results, in the order the windows were given."""

    objective: float
    now: float
    results: tuple[WindowResult, ...]

    @property
    def firing(self) -> tuple[WindowResult, ...]:
        return tuple(result for result in self.results if result.firing)

    @property
    def severity(self) -> str | None:
        """Most severe firing severity, or ``None`` when nothing fires."""
        severities = [result.window.severity for result in self.firing]
        return min(severities, key=_SEVERITY_RANK.__getitem__, default=None)

    def to_dict(self) -> dict[str, object]:
        return {
            "objective": self.objective,
            "now": self.now,
            "severity": self.severity,
            "results": [result.to_dict() for result in self.results],
        }


def _error_ratio(
    samples: Sequence[AvailabilitySample], now: float, window_s: float
) -> float:
    start = now - window_s
    total = good = 0
    for sample in samples:
        if start < sample.timestamp <= now:
            total += sample.total
            good += sample.good
    return 0.0 if total == 0 else (total - good) / total


def _check_samples(samples: Iterable[AvailabilitySample]) -> tuple[AvailabilitySample, ...]:
    checked = tuple(samples)
    for sample in checked:
        if not isinstance(sample, AvailabilitySample):
            raise TypeError(
                f"samples must be AvailabilitySample, got {type(sample).__name__}"
            )
    return checked


def burn_rate(
    samples: Iterable[AvailabilitySample],
    objective: float,
    window_s: float,
    now: float,
) -> float:
    """Return the burn rate over ``(now - window_s, now]``, rounded to 6 places."""
    budget = 1.0 - _require_objective(objective)
    window = _require_real(window_s, "window_s")
    if window <= 0:
        raise ValueError(f"window_s must be positive, got {window}")
    end = _require_real(now, "now")
    return round(_error_ratio(_check_samples(samples), end, window) / budget, 6)


def evaluate_burn_rates(
    samples: Iterable[AvailabilitySample],
    objective: float,
    *,
    now: float | None = None,
    windows: Sequence[BurnWindow] = DEFAULT_WINDOWS,
) -> BurnRateReport:
    """Evaluate every window pair against ``samples`` at ``now``."""
    target = _require_objective(objective)
    checked = _check_samples(samples)
    if now is None:
        end = max((sample.timestamp for sample in checked), default=0.0)
    else:
        end = _require_real(now, "now")
    windows = tuple(windows)
    if not windows:
        raise ValueError("at least one burn window is required")
    names = [window.name for window in windows if isinstance(window, BurnWindow)]
    if len(names) != len(windows):
        raise TypeError("windows must contain only BurnWindow instances")
    if len(set(names)) != len(names):
        raise ValueError("burn window names must be unique")

    results = []
    for window in windows:
        long_rate = burn_rate(checked, target, window.long_window_s, end)
        short_rate = burn_rate(checked, target, window.short_window_s, end)
        firing = long_rate >= window.threshold and short_rate >= window.threshold
        results.append(WindowResult(window, long_rate, short_rate, firing))
    return BurnRateReport(objective=target, now=float(end), results=tuple(results))
