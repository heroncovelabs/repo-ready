"""Gate a change on benchmark timings compared against a baseline.

Pure standard library.  :func:`evaluateBenchmarkRegressionGate` takes two
injected mappings, ``baseline`` and ``candidate``, from benchmark name to a
non-empty list or tuple of timing samples in seconds.  Each side of a
benchmark is reduced to the median of its samples, which damps one-off
outliers, and the medians are compared inside a :class:`ToleranceBand`:

    allowed = max(baseline * band.relative, band.absolute)

A candidate slower than the baseline by more than ``allowed`` is a
regression, one faster by more than ``allowed`` is an improvement, and
anything in between is noise.  A default band applies to every benchmark and
``bands`` may override it per benchmark.  The gate behaves the same for
public repo and private repo benchmark suites and its result feeds the
Graded review evidence.

Comparisons are sorted by benchmark name, so identical inputs always yield
identical reports.  Inputs of the wrong type raise :class:`TypeError` and
out-of-range values raise :class:`ValueError`.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

__all__ = [
    "IMPROVED",
    "MISSING",
    "NEW",
    "REGRESSED",
    "SIGNATURE",
    "STATUSES",
    "UNCHANGED",
    "BenchmarkComparison",
    "GateReport",
    "ToleranceBand",
    "evaluateBenchmarkRegressionGate",
    "renderGateSummary",
]

#: Comparison statuses.
REGRESSED = "regressed"
IMPROVED = "improved"
UNCHANGED = "unchanged"
MISSING = "missing"
NEW = "new"
STATUSES: tuple[str, ...] = (REGRESSED, MISSING, IMPROVED, UNCHANGED, NEW)

#: Sign-off line appended to rendered summaries.
SIGNATURE = "The Ormas team"


def _require_non_negative(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number, got {type(value).__name__}")
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return float(value)


@dataclass(frozen=True)
class ToleranceBand:
    """Noise allowed around a baseline: a ``relative`` fraction or ``absolute`` seconds, whichever is larger."""

    relative: float = 0.05
    absolute: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "relative", _require_non_negative(self.relative, "relative"))
        object.__setattr__(self, "absolute", _require_non_negative(self.absolute, "absolute"))

    def allowance(self, baseline: float) -> float:
        """Return the largest delta from ``baseline`` still treated as noise."""
        return max(baseline * self.relative, self.absolute)


@dataclass(frozen=True)
class BenchmarkComparison:
    """Outcome for one benchmark; timing fields are ``None`` when a side is absent."""

    name: str
    status: str
    baseline: float | None
    candidate: float | None
    delta: float | None
    allowed: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GateReport:
    """All comparisons, sorted by name, and whether the gate passes."""

    comparisons: tuple[BenchmarkComparison, ...]
    fail_on_missing: bool = True

    @property
    def failures(self) -> tuple[BenchmarkComparison, ...]:
        blocking = {REGRESSED, MISSING} if self.fail_on_missing else {REGRESSED}
        return tuple(item for item in self.comparisons if item.status in blocking)

    @property
    def passed(self) -> bool:
        return not self.failures

    def counts(self) -> dict[str, int]:
        """Return the number of comparisons per status, in :data:`STATUSES` order."""
        return {status: sum(item.status == status for item in self.comparisons) for status in STATUSES}

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "counts": self.counts(),
            "comparisons": [item.to_dict() for item in self.comparisons],
        }


def _median_timings(timings: object, name: str) -> dict[str, float]:
    """Validate a benchmark-to-samples mapping and reduce each entry to its median."""
    if not isinstance(timings, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(timings).__name__}")
    medians: dict[str, float] = {}
    for bench, samples in timings.items():
        if not isinstance(bench, str) or not bench.strip():
            raise ValueError(f"{name} benchmark names must be non-empty strings, got {bench!r}")
        if not isinstance(samples, (list, tuple)):
            raise TypeError(f"{name}[{bench!r}] must be a list or tuple, got {type(samples).__name__}")
        if not samples:
            raise ValueError(f"{name}[{bench!r}] must hold at least one sample")
        values = [
            _require_non_negative(sample, f"{name}[{bench!r}][{index}]")
            for index, sample in enumerate(samples)
        ]
        medians[bench] = statistics.median(values)
    return medians


def _validate_bands(bands: object, known: set[str]) -> Mapping[str, ToleranceBand]:
    """Return the per-benchmark overrides after checking each names a known benchmark."""
    if bands is None:
        return {}
    if not isinstance(bands, Mapping):
        raise TypeError(f"bands must be a mapping, got {type(bands).__name__}")
    for bench, band in bands.items():
        if not isinstance(band, ToleranceBand):
            raise TypeError(f"bands[{bench!r}] must be a ToleranceBand, got {type(band).__name__}")
        if bench not in known:
            # An override for an unknown benchmark is almost always a typo.
            raise ValueError(f"bands[{bench!r}] names an unknown benchmark")
    return bands


def _compare(name: str, baseline: float, candidate: float, band: ToleranceBand) -> BenchmarkComparison:
    delta = candidate - baseline
    allowed = band.allowance(baseline)
    if delta > allowed:
        status = REGRESSED
    elif -delta > allowed:
        status = IMPROVED
    else:
        status = UNCHANGED
    return BenchmarkComparison(name, status, baseline, candidate, delta, allowed)


def evaluateBenchmarkRegressionGate(
    baseline: object,
    candidate: object,
    *,
    default_band: ToleranceBand | None = None,
    bands: Mapping[str, ToleranceBand] | None = None,
    fail_on_missing: bool = True,
) -> GateReport:
    """Compare ``candidate`` timings with ``baseline`` timings.

    Benchmarks only in ``baseline`` are reported as :data:`MISSING` and fail
    the gate unless ``fail_on_missing`` is false; benchmarks only in
    ``candidate`` are reported as :data:`NEW` and never fail it.

    Raises:
        TypeError: When an argument or sample has the wrong type.
        ValueError: When a name is blank, a sample list is empty, a sample is
            negative or not finite, or ``bands`` names an unknown benchmark.
    """
    if not isinstance(fail_on_missing, bool):
        raise TypeError(f"fail_on_missing must be a boolean, got {type(fail_on_missing).__name__}")
    default = ToleranceBand() if default_band is None else default_band
    if not isinstance(default, ToleranceBand):
        raise TypeError(f"default_band must be a ToleranceBand, got {type(default).__name__}")
    base = _median_timings(baseline, "baseline")
    cand = _median_timings(candidate, "candidate")
    names = set(base) | set(cand)
    overrides = _validate_bands(bands, names)
    comparisons: list[BenchmarkComparison] = []
    for name in sorted(names):
        if name not in cand:
            comparisons.append(BenchmarkComparison(name, MISSING, base[name], None, None, None))
        elif name not in base:
            comparisons.append(BenchmarkComparison(name, NEW, None, cand[name], None, None))
        else:
            comparisons.append(_compare(name, base[name], cand[name], overrides.get(name, default)))
    return GateReport(tuple(comparisons), fail_on_missing)


def _seconds(value: float | None) -> str:
    return "-" if value is None else f"{value:.6f}s"


def renderGateSummary(report: GateReport) -> str:
    """Render ``report`` as a plain-text summary signed by :data:`SIGNATURE`."""
    if not isinstance(report, GateReport):
        raise TypeError(f"report must be a GateReport, got {type(report).__name__}")
    verdict = "PASS" if report.passed else "FAIL"
    counts = ", ".join(f"{status}={count}" for status, count in report.counts().items())
    lines = [f"Benchmark regression gate: {verdict} ({counts})"]
    for item in report.comparisons:
        delta = "-" if item.delta is None else f"{item.delta:+.6f}s"
        lines.append(
            f"- {item.name}: {item.status} baseline={_seconds(item.baseline)} "
            f"candidate={_seconds(item.candidate)} delta={delta} allowed={_seconds(item.allowed)}"
        )
    lines.append("")
    lines.append(f"-- {SIGNATURE}")
    return "\n".join(lines)
