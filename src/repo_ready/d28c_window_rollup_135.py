"""Roll metric samples up into fixed or tumbling UTC time windows (variant d28c-135).

Pure standard library.  Records are mappings with:

- ``metric``: non-empty metric name, required;
- ``ts``: the sample time, required, as epoch seconds (``int``/``float``), a
  timezone-aware :class:`datetime.datetime`, or an ISO-8601 string with an
  explicit offset (``Z`` or ``+00:00`` style);
- ``value``: a finite ``int`` or ``float``, required.

Windows are half-open ``[start, end)`` intervals of ``width_s`` seconds whose
boundaries are aligned to ``origin`` (epoch seconds, default the Unix epoch):

- :func:`tumbling_rollup` covers, per metric, every window from the first to
  the last observed sample;
- :func:`fixed_rollup` covers every window of an explicit ``[start, end)``
  range for every metric seen inside it; samples outside the range are dropped.

Windows with no samples are gap-filled with a zero count and ``None``
statistics.  Percentiles use the nearest-rank method, so ``p50`` and ``p95``
are always observed values.  Buckets are ordered by metric, then window start.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone

__all__ = [
    "MAX_BUCKETS",
    "Sample",
    "WindowBucket",
    "fixed_rollup",
    "parse_sample",
    "percentile",
    "tumbling_rollup",
]

#: Upper bound on buckets produced per call, so gap filling stays bounded.
MAX_BUCKETS = 100_000


@dataclass(frozen=True)
class Sample:
    """One validated metric observation; ``ts`` is UTC epoch seconds."""

    metric: str
    ts: float
    value: float


@dataclass(frozen=True)
class WindowBucket:
    """Summary of one metric over one ``[start, end)`` window."""

    metric: str
    start: int
    end: int
    count: int
    total: float
    minimum: float | None
    maximum: float | None
    p50: float | None
    p95: float | None

    @property
    def is_gap(self) -> bool:
        return self.count == 0

    @property
    def start_iso(self) -> str:
        return _to_iso(self.start)

    @property
    def end_iso(self) -> str:
        return _to_iso(self.end)


def percentile(values: Iterable[float], q: float) -> float:
    """Return the nearest-rank ``q`` percentile (``0 < q <= 100``) of ``values``."""
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0 < q <= 100:
        raise ValueError(f"percentile q must be in (0, 100], got {q!r}")
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile of an empty sequence is undefined")
    rank = math.ceil(q / 100 * len(ordered))
    return ordered[rank - 1]


def parse_sample(record: Mapping[str, object]) -> Sample:
    """Validate one raw record and return it as a :class:`Sample`."""
    if not isinstance(record, Mapping):
        raise ValueError(f"record must be a mapping, got {type(record).__name__}")
    metric = record.get("metric")
    if not isinstance(metric, str) or not metric.strip():
        raise ValueError(f"record metric must be a non-empty string, got {metric!r}")
    if "ts" not in record:
        raise ValueError(f"record for {metric.strip()!r} is missing 'ts'")
    if "value" not in record:
        raise ValueError(f"record for {metric.strip()!r} is missing 'value'")
    return Sample(
        metric=metric.strip(),
        ts=_parse_ts(record["ts"]),
        value=_finite_number(record["value"], "value"),
    )


def tumbling_rollup(
    records: Iterable[Mapping[str, object]],
    *,
    width_s: int,
    origin: int = 0,
) -> list[WindowBucket]:
    """Roll records into tumbling windows spanning each metric's observed range."""
    width = _positive_int(width_s, "width_s")
    anchor = _int(origin, "origin")
    by_metric = _group(parse_sample(record) for record in records)
    buckets: list[WindowBucket] = []
    for metric in sorted(by_metric):
        samples = by_metric[metric]
        first = _window_start(min(s.ts for s in samples), width, anchor)
        last = _window_start(max(s.ts for s in samples), width, anchor)
        _check_bucket_budget(len(buckets) + (last - first) // width + 1)
        buckets.extend(_summarise(metric, samples, first, last + width, width))
    return buckets


def fixed_rollup(
    records: Iterable[Mapping[str, object]],
    *,
    start: int,
    end: int,
    width_s: int,
) -> list[WindowBucket]:
    """Roll records into every ``width_s`` window of the fixed ``[start, end)`` range.

    ``end - start`` must be a positive multiple of ``width_s``.
    """
    width = _positive_int(width_s, "width_s")
    lo = _int(start, "start")
    hi = _int(end, "end")
    if hi <= lo:
        raise ValueError(f"end ({hi}) must be greater than start ({lo})")
    if (hi - lo) % width:
        raise ValueError(f"range {hi - lo}s is not a multiple of width_s ({width})")
    samples = (parse_sample(record) for record in records)
    by_metric = _group(s for s in samples if lo <= s.ts < hi)
    _check_bucket_budget(len(by_metric) * ((hi - lo) // width))
    buckets: list[WindowBucket] = []
    for metric in sorted(by_metric):
        buckets.extend(_summarise(metric, by_metric[metric], lo, hi, width))
    return buckets


def _summarise(
    metric: str, samples: list[Sample], lo: int, hi: int, width: int
) -> list[WindowBucket]:
    values_by_start: dict[int, list[float]] = {}
    for sample in samples:
        values_by_start.setdefault(_window_start(sample.ts, width, lo), []).append(sample.value)
    return [
        _bucket(metric, window, window + width, values_by_start.get(window, []))
        for window in range(lo, hi, width)
    ]


def _bucket(metric: str, start: int, end: int, values: list[float]) -> WindowBucket:
    if not values:
        return WindowBucket(metric, start, end, 0, 0.0, None, None, None, None)
    ordered = sorted(values)
    return WindowBucket(
        metric=metric,
        start=start,
        end=end,
        count=len(ordered),
        total=math.fsum(ordered),
        minimum=ordered[0],
        maximum=ordered[-1],
        p50=percentile(ordered, 50),
        p95=percentile(ordered, 95),
    )


def _group(samples: Iterable[Sample]) -> dict[str, list[Sample]]:
    grouped: dict[str, list[Sample]] = {}
    for sample in samples:
        grouped.setdefault(sample.metric, []).append(sample)
    return grouped


def _window_start(ts: float, width: int, origin: int) -> int:
    return origin + math.floor((ts - origin) / width) * width


def _check_bucket_budget(count: int) -> None:
    if count > MAX_BUCKETS:
        raise ValueError(f"rollup would produce {count} buckets, more than {MAX_BUCKETS}")


def _parse_ts(raw: object) -> float:
    if isinstance(raw, datetime):
        moment = raw
    elif isinstance(raw, str):
        try:
            moment = datetime.fromisoformat(raw.strip())
        except ValueError:
            raise ValueError(f"invalid ISO-8601 timestamp {raw!r}") from None
    else:
        return _finite_number(raw, "ts")
    if moment.tzinfo is None or moment.utcoffset() is None:
        raise ValueError(f"timestamp {raw!r} must carry a UTC offset")
    return moment.timestamp()


def _finite_number(raw: object, field: str) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{field} must be a number, got {raw!r}")
    if not math.isfinite(raw):
        raise ValueError(f"{field} must be finite, got {raw!r}")
    return float(raw)


def _int(raw: object, field: str) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"{field} must be an integer, got {raw!r}")
    return raw


def _positive_int(raw: object, field: str) -> int:
    value = _int(raw, field)
    if value <= 0:
        raise ValueError(f"{field} must be positive, got {value}")
    return value


def _to_iso(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, tz=timezone.utc).isoformat().replace("+00:00", "Z")
