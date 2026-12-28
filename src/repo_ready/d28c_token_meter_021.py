"""Aggregate model token-usage records into exact microdollar totals.

``aggregate_usage`` groups :class:`UsageRecord` values by model and reports
integer token counts, integer microdollar costs and cache-hit ratios as exact
:class:`fractions.Fraction` values (no floating point is involved).

Records whose cost is unknown (``cost_microdollars is None``) are isolated:
their tokens are counted, but they never contribute to a cost total.  Instead
they are reported through ``unknown_cost_records`` so a caller can tell that a
total is a lower bound.

Output is deterministic: models are sorted by name and all totals are exact
integers or fractions.  Invalid input raises ``TypeError`` for a wrong type and
``ValueError`` for a right type with an out-of-range or empty value.  Only the
standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

__all__ = [
    "ModelUsage",
    "UsageRecord",
    "UsageSummary",
    "UsageTotals",
    "aggregate_usage",
    "usage_record_from_mapping",
]

_RECORD_KEYS = frozenset(
    {"model", "input_tokens", "output_tokens", "cached_input_tokens", "cost_microdollars"}
)
_REQUIRED_KEYS = frozenset({"model", "input_tokens", "output_tokens"})


def _check_int(name: str, value: object, *, minimum: int = 0) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _check_model(value: object) -> str:
    if type(value) is not str:
        raise TypeError(f"model must be a str, not {type(value).__name__}")
    if not value.strip():
        raise ValueError("model must be a non-empty string")
    return value


@dataclass(frozen=True)
class UsageRecord:
    """One model usage event.

    ``cached_input_tokens`` counts input tokens served from cache and must not
    exceed ``input_tokens``.  ``cost_microdollars`` is the exact cost in
    millionths of a dollar, or ``None`` when the cost is unknown.
    """

    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    cost_microdollars: int | None = None

    def __post_init__(self) -> None:
        _check_model(self.model)
        _check_int("input_tokens", self.input_tokens)
        _check_int("output_tokens", self.output_tokens)
        _check_int("cached_input_tokens", self.cached_input_tokens)
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError(
                "cached_input_tokens must not exceed input_tokens "
                f"({self.cached_input_tokens} > {self.input_tokens})"
            )
        if self.cost_microdollars is not None:
            _check_int("cost_microdollars", self.cost_microdollars)

    @property
    def has_known_cost(self) -> bool:
        return self.cost_microdollars is not None


def usage_record_from_mapping(data: Mapping[str, Any]) -> UsageRecord:
    """Build a :class:`UsageRecord` from a mapping, rejecting unknown keys.

    ``model``, ``input_tokens`` and ``output_tokens`` are required.
    ``cached_input_tokens`` defaults to ``0`` and ``cost_microdollars`` to
    ``None`` (unknown cost).
    """
    if not isinstance(data, Mapping):
        raise TypeError(f"record must be a mapping, not {type(data).__name__}")
    keys = set(data.keys())
    unknown = keys - _RECORD_KEYS
    if unknown:
        raise ValueError(f"unknown record keys: {sorted(map(str, unknown))}")
    missing = _REQUIRED_KEYS - keys
    if missing:
        raise ValueError(f"missing record keys: {sorted(missing)}")
    return UsageRecord(
        model=data["model"],
        input_tokens=data["input_tokens"],
        output_tokens=data["output_tokens"],
        cached_input_tokens=data.get("cached_input_tokens", 0),
        cost_microdollars=data.get("cost_microdollars", None),
    )


@dataclass(frozen=True)
class UsageTotals:
    """Exact totals over a set of usage records."""

    record_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    known_cost_microdollars: int = 0
    unknown_cost_records: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cache_hit_ratio(self) -> Fraction | None:
        """Cached input tokens over input tokens, or ``None`` if no input."""
        if self.input_tokens == 0:
            return None
        return Fraction(self.cached_input_tokens, self.input_tokens)


@dataclass(frozen=True)
class ModelUsage(UsageTotals):
    """Totals for a single model."""

    model: str = ""


@dataclass(frozen=True)
class UsageSummary:
    """Per-model totals sorted by model name, plus overall ``total``."""

    by_model: tuple[ModelUsage, ...] = field(default_factory=tuple)
    total: UsageTotals = field(default_factory=UsageTotals)

    @property
    def has_unknown_cost(self) -> bool:
        return self.total.unknown_cost_records > 0


def aggregate_usage(records: Iterable[UsageRecord]) -> UsageSummary:
    """Aggregate usage records per model and overall.

    Each element must be a :class:`UsageRecord`.  An empty iterable yields an
    empty summary.  Unknown-cost records add their tokens but no cost.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of UsageRecord, not " + type(records).__name__)
    try:
        iterator = iter(records)
    except TypeError:
        raise TypeError(
            f"records must be an iterable of UsageRecord, not {type(records).__name__}"
        ) from None

    counters: dict[str, dict[str, int]] = {}
    for record in iterator:
        if not isinstance(record, UsageRecord):
            raise TypeError(
                f"every record must be a UsageRecord, not {type(record).__name__}"
            )
        c = counters.setdefault(
            record.model,
            {
                "record_count": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_input_tokens": 0,
                "known_cost_microdollars": 0,
                "unknown_cost_records": 0,
            },
        )
        c["record_count"] += 1
        c["input_tokens"] += record.input_tokens
        c["output_tokens"] += record.output_tokens
        c["cached_input_tokens"] += record.cached_input_tokens
        if record.has_known_cost:
            c["known_cost_microdollars"] += record.cost_microdollars  # type: ignore[operator]
        else:
            c["unknown_cost_records"] += 1

    by_model = tuple(
        ModelUsage(model=name, **counters[name]) for name in sorted(counters)
    )
    total = UsageTotals(
        record_count=sum(m.record_count for m in by_model),
        input_tokens=sum(m.input_tokens for m in by_model),
        output_tokens=sum(m.output_tokens for m in by_model),
        cached_input_tokens=sum(m.cached_input_tokens for m in by_model),
        known_cost_microdollars=sum(m.known_cost_microdollars for m in by_model),
        unknown_cost_records=sum(m.unknown_cost_records for m in by_model),
    )
    return UsageSummary(by_model=by_model, total=total)
