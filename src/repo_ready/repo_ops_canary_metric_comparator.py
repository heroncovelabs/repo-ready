"""Compare canary and baseline metric histograms and recommend a rollout action.

Pure standard library.  :func:`compare_canary` takes two snapshots, one for the
baseline and one for the canary, and returns ``promote``, ``hold`` or
``rollback``.  It works the same for a service built from a public repo or a
private repo, and never performs I/O.

A snapshot is a mapping with:

- ``latency``: a non-empty mapping of bucket upper bound to the number of
  observations in that bucket.  Counts are per bucket, **not** cumulative.
  Bounds are positive numbers (or numeric strings, as decoded from JSON); the
  overflow bucket is ``"+Inf"``.  Both snapshots must use the same bounds.
- ``errors``: an optional mapping of error class (for example ``"500"`` or
  ``"timeout"``) to count.  Omitted means no errors.
- ``requests``: an optional total request count, the denominator of the error
  rate.  Defaults to the number of latency observations.

A latency quantile is reported as the upper bound of the bucket holding that
rank, so ratios move in bucket-sized steps.  A quantile in the overflow bucket
only has a lower limit (the largest finite bound): it causes a rollback when
that limit already breaches the rollback ratio, and a hold otherwise.

The verdict is the most severe signal.  A signal must be strictly above a
threshold to trip it.  When either side has fewer than ``min_requests``
requests or latency observations, the verdict is ``hold`` and no other signal
is evaluated, because the evidence is too thin to act on.

Malformed input raises :class:`TypeError` (wrong type) or :class:`ValueError`
(wrong value).  Arithmetic on thresholds is exact, and identical inputs always
produce identical results.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

__all__ = [
    "HOLD",
    "PROMOTE",
    "ROLLBACK",
    "CanaryComparison",
    "CanaryThresholds",
    "QuantileComparison",
    "Snapshot",
    "compare_canary",
    "format_canary_report_md",
    "parse_snapshot",
]

PROMOTE = "promote"
HOLD = "hold"
ROLLBACK = "rollback"

_SEVERITY = {PROMOTE: 0, HOLD: 1, ROLLBACK: 2}
_OVERFLOW = "+Inf"


def _is_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isinstance(value, int) or math.isfinite(value)


def _exact(value: int | float) -> Fraction:
    """Convert through ``str`` so that ``0.005`` means exactly 5/1000."""
    return Fraction(str(value))


@dataclass(frozen=True)
class CanaryThresholds:
    """Limits separating ``promote`` from ``hold`` and ``rollback``.

    Error rate limits are absolute increases over the baseline rate (``0.005``
    is half a percentage point).  Latency limits are canary/baseline ratios.
    """

    min_requests: int = 100
    error_rate_hold_delta: float = 0.005
    error_rate_rollback_delta: float = 0.02
    latency_hold_ratio: float = 1.10
    latency_rollback_ratio: float = 1.25
    quantiles: tuple[float, ...] = (0.5, 0.95, 0.99)

    def __post_init__(self) -> None:
        if isinstance(self.min_requests, bool) or not isinstance(self.min_requests, int):
            raise TypeError("min_requests must be an integer")
        if self.min_requests < 1:
            raise ValueError("min_requests must be at least 1")
        for name in (
            "error_rate_hold_delta",
            "error_rate_rollback_delta",
            "latency_hold_ratio",
            "latency_rollback_ratio",
        ):
            if not _is_number(getattr(self, name)):
                raise ValueError(f"{name} must be a finite number")
        if not 0 <= self.error_rate_hold_delta <= self.error_rate_rollback_delta:
            raise ValueError("error rate deltas must satisfy 0 <= hold <= rollback")
        if not 1 <= self.latency_hold_ratio <= self.latency_rollback_ratio:
            raise ValueError("latency ratios must satisfy 1 <= hold <= rollback")
        if not isinstance(self.quantiles, tuple) or not self.quantiles:
            raise ValueError("quantiles must be a non-empty tuple")
        if not all(_is_number(q) and 0 < q <= 1 for q in self.quantiles):
            raise ValueError("quantiles must be numbers in (0, 1]")
        if list(self.quantiles) != sorted(set(self.quantiles)):
            raise ValueError("quantiles must be unique and ascending")


@dataclass(frozen=True)
class Snapshot:
    """A validated snapshot; ``latency`` is sorted by bucket bound."""

    latency: tuple[tuple[float, int], ...]
    errors: tuple[tuple[str, int], ...]
    requests: int

    @property
    def samples(self) -> int:
        return sum(count for _, count in self.latency)

    @property
    def error_count(self) -> int:
        return sum(count for _, count in self.errors)


@dataclass(frozen=True)
class QuantileComparison:
    """One latency quantile.  A value of ``math.inf`` is the overflow bucket."""

    quantile: float
    baseline: float
    canary: float
    verdict: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "quantile": self.quantile,
            "baseline": _json_bound(self.baseline),
            "canary": _json_bound(self.canary),
            "verdict": self.verdict,
        }


@dataclass(frozen=True)
class CanaryComparison:
    """The verdict, why it was reached, and the figures behind it."""

    verdict: str
    reasons: tuple[str, ...]
    baseline_requests: int
    canary_requests: int
    baseline_error_rate: float | None
    canary_error_rate: float | None
    error_classes: tuple[tuple[str, int, int], ...]  # (class, baseline, canary)
    quantiles: tuple[QuantileComparison, ...]

    def to_dict(self) -> dict[str, Any]:
        """Return a strictly JSON-serialisable form (no infinities)."""
        return {
            "verdict": self.verdict,
            "reasons": list(self.reasons),
            "baseline_requests": self.baseline_requests,
            "canary_requests": self.canary_requests,
            "baseline_error_rate": self.baseline_error_rate,
            "canary_error_rate": self.canary_error_rate,
            "error_classes": [
                {"class": name, "baseline": before, "canary": after}
                for name, before, after in self.error_classes
            ],
            "quantiles": [item.to_dict() for item in self.quantiles],
        }


def _json_bound(value: float) -> float | str:
    return _OVERFLOW if math.isinf(value) else value


def _bound_text(value: float) -> str:
    if math.isinf(value):
        return _OVERFLOW
    return str(int(value)) if value.is_integer() else repr(value)


def _parse_bound(raw: object, where: str) -> float:
    if isinstance(raw, str):
        if raw.strip() == _OVERFLOW:
            return math.inf
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"{where}: invalid bucket bound {raw!r}") from None
    elif isinstance(raw, (int, float)) and not isinstance(raw, bool):
        try:
            value = float(raw)
        except OverflowError:
            raise ValueError(f"{where}: bucket bound is too large") from None
        if value == math.inf:
            return value
    else:
        raise TypeError(f"{where}: bucket bound must be a number or string")
    # Only the explicit overflow spellings above may produce an infinity.
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{where}: bucket bound must be positive, got {raw!r}")
    return value


def _parse_count(value: object, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{where} must be an integer")
    if value < 0:
        raise ValueError(f"{where} must not be negative")
    return value


def parse_snapshot(snapshot: Mapping[str, Any], label: str = "snapshot") -> Snapshot:
    """Validate one snapshot mapping; ``label`` prefixes error messages."""
    if not isinstance(snapshot, Mapping):
        raise TypeError(f"{label} must be a mapping")
    unknown = sorted(str(key) for key in snapshot.keys() - {"latency", "errors", "requests"})
    if unknown:
        raise ValueError(f"{label} has unknown keys: {', '.join(unknown)}")

    histogram = snapshot.get("latency")
    if not isinstance(histogram, Mapping):
        raise TypeError(f"{label}.latency must be a mapping")
    if not histogram:
        raise ValueError(f"{label}.latency must declare at least one bucket")
    buckets: dict[float, int] = {}
    for raw, count in histogram.items():
        bound = _parse_bound(raw, f"{label}.latency")
        if bound in buckets:
            raise ValueError(f"{label}.latency repeats bucket bound {_bound_text(bound)}")
        buckets[bound] = _parse_count(count, f"{label}.latency[{raw!r}]")

    raw_errors = snapshot.get("errors", {})
    if not isinstance(raw_errors, Mapping):
        raise TypeError(f"{label}.errors must be a mapping")
    errors: dict[str, int] = {}
    for name, count in raw_errors.items():
        if not isinstance(name, str):
            raise TypeError(f"{label}.errors keys must be strings")
        if not name.strip():
            raise ValueError(f"{label}.errors keys must not be blank")
        errors[name] = _parse_count(count, f"{label}.errors[{name!r}]")

    samples = sum(buckets.values())
    requests = _parse_count(snapshot.get("requests", samples), f"{label}.requests")
    if sum(errors.values()) > requests:
        raise ValueError(f"{label} has more errors than requests")
    return Snapshot(tuple(sorted(buckets.items())), tuple(sorted(errors.items())), requests)


def _quantile(snapshot: Snapshot, quantile: float) -> float:
    """Upper bound of the bucket holding the nearest-rank ``quantile``."""
    rank = math.ceil(_exact(quantile) * snapshot.samples)
    seen = 0
    for bound, count in snapshot.latency:
        seen += count
        if seen >= rank:
            return bound
    raise AssertionError("rank exceeds the number of observations")


def _level(value: Fraction, hold: float, rollback: float) -> str:
    if value > _exact(rollback):
        return ROLLBACK
    if value > _exact(hold):
        return HOLD
    return PROMOTE


def _latency_level(
    baseline: float, canary: float, largest_finite: float, limits: CanaryThresholds
) -> str:
    if math.isinf(baseline):
        # Both in overflow is unmeasurable; a finite canary is no regression.
        return HOLD if math.isinf(canary) else PROMOTE
    floor = largest_finite if math.isinf(canary) else canary
    level = _level(
        Fraction(floor) / Fraction(baseline),
        limits.latency_hold_ratio,
        limits.latency_rollback_ratio,
    )
    if math.isinf(canary) and level != ROLLBACK:
        return HOLD
    return level


def compare_canary(
    baseline: Mapping[str, Any],
    canary: Mapping[str, Any],
    thresholds: CanaryThresholds | None = None,
) -> CanaryComparison:
    """Compare ``canary`` against ``baseline`` and recommend a rollout action.

    Raises:
        TypeError: When a snapshot or ``thresholds`` has the wrong type.
        ValueError: When a snapshot value is invalid or the two latency
            histograms use different bucket bounds.
    """
    limits = CanaryThresholds() if thresholds is None else thresholds
    if not isinstance(limits, CanaryThresholds):
        raise TypeError("thresholds must be a CanaryThresholds")
    old = parse_snapshot(baseline, "baseline")
    new = parse_snapshot(canary, "canary")
    bounds = [bound for bound, _ in old.latency]
    if bounds != [bound for bound, _ in new.latency]:
        raise ValueError("baseline and canary latency bucket bounds differ")

    old_errors, new_errors = dict(old.errors), dict(new.errors)
    error_classes = tuple(
        (name, old_errors.get(name, 0), new_errors.get(name, 0))
        for name in sorted(old_errors.keys() | new_errors.keys())
    )
    old_rate = Fraction(old.error_count, old.requests) if old.requests else None
    new_rate = Fraction(new.error_count, new.requests) if new.requests else None

    reasons: list[str] = []
    levels = [PROMOTE]
    for label, side in (("baseline", old), ("canary", new)):
        for unit, seen in (("requests", side.requests), ("latency observations", side.samples)):
            if seen < limits.min_requests:
                levels.append(HOLD)
                reasons.append(f"{label} has {seen} {unit}; needs {limits.min_requests}")

    quantiles: list[QuantileComparison] = []
    if not reasons:
        assert old_rate is not None and new_rate is not None
        level = _level(
            new_rate - old_rate,
            limits.error_rate_hold_delta,
            limits.error_rate_rollback_delta,
        )
        if level != PROMOTE:
            levels.append(level)
            reasons.append(
                f"{level}: error rate rose from {float(old_rate):.4%} to {float(new_rate):.4%}"
            )
        largest_finite = max((b for b in bounds if math.isfinite(b)), default=0.0)
        for quantile in limits.quantiles:
            before, after = _quantile(old, quantile), _quantile(new, quantile)
            level = _latency_level(before, after, largest_finite, limits)
            quantiles.append(QuantileComparison(quantile, before, after, level))
            if level != PROMOTE:
                levels.append(level)
                reasons.append(
                    f"{level}: latency quantile {quantile} moved from "
                    f"{_bound_text(before)} to {_bound_text(after)}"
                )

    verdict = max(levels, key=_SEVERITY.__getitem__)
    return CanaryComparison(
        verdict=verdict,
        reasons=tuple(reasons),
        baseline_requests=old.requests,
        canary_requests=new.requests,
        baseline_error_rate=None if old_rate is None else float(old_rate),
        canary_error_rate=None if new_rate is None else float(new_rate),
        error_classes=error_classes,
        quantiles=tuple(quantiles),
    )


def _cell(text: str) -> str:
    return " ".join(text.split()).replace("|", "\\|")


def format_canary_report_md(comparison: CanaryComparison) -> str:
    """Render ``comparison`` as a deterministic Markdown report."""
    rates = [
        "n/a" if rate is None else f"{rate:.4%}"
        for rate in (comparison.baseline_error_rate, comparison.canary_error_rate)
    ]
    lines = [
        "## Canary metric comparison",
        "",
        f"**Verdict:** {comparison.verdict}",
        "",
        "| Metric | Baseline | Canary |",
        "| --- | ---: | ---: |",
        f"| Requests | {comparison.baseline_requests} | {comparison.canary_requests} |",
        f"| Error rate | {rates[0]} | {rates[1]} |",
    ]
    lines += [
        f"| Latency q={item.quantile} | {_bound_text(item.baseline)} "
        f"| {_bound_text(item.canary)} |"
        for item in comparison.quantiles
    ]
    lines += [
        f"| Errors: {_cell(name)} | {before} | {after} |"
        for name, before, after in comparison.error_classes
    ]
    if comparison.reasons:
        lines += ["", "### Reasons", ""]
        lines += [f"- {reason}" for reason in comparison.reasons]
    lines += ["", "Graded by The Ormas team."]
    return "\n".join(lines) + "\n"
