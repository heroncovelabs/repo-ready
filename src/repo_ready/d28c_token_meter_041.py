"""Aggregate model token usage into exact microdollar totals.

:class:`UsageRecord` describes one model call: the model name, input tokens
(of which ``cached_input_tokens`` were served from the prompt cache), output
tokens and the cost in integer microdollars.  A cost of ``None`` means the
cost is unknown; such a record still contributes its tokens, but it is kept
out of every cost total and counted separately instead.

:func:`aggregate_usage` groups records by model and returns a
:class:`UsageSummary` with per-model and overall totals.  Models are sorted by
name, so identical input always yields identical output.  Cache-hit ratios
are exact :class:`fractions.Fraction` values (``cached / input``), or ``None``
when there were no input tokens.  Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "MAX_COUNT",
    "ModelUsage",
    "UsageRecord",
    "UsageSummary",
    "aggregate_usage",
    "cache_hit_ratio",
    "usage_record_from_mapping",
]

MAX_COUNT = 2**63 - 1
"""Largest accepted token count or microdollar cost for a single record."""

_RECORD_KEYS = frozenset(
    {"model", "input_tokens", "output_tokens", "cached_input_tokens", "cost_microdollars"}
)


def _check_count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must not be negative, got {value}")
    if value > MAX_COUNT:
        raise ValueError(f"{name} must be at most {MAX_COUNT}, got {value}")
    return value


def cache_hit_ratio(cached_input_tokens: int, input_tokens: int) -> Fraction | None:
    """Return ``cached_input_tokens / input_tokens`` exactly, or ``None`` if there are no input tokens."""
    cached = _check_count("cached_input_tokens", cached_input_tokens)
    total = _check_count("input_tokens", input_tokens)
    if cached > total:
        raise ValueError("cached_input_tokens must not exceed input_tokens")
    if total == 0:
        return None
    return Fraction(cached, total)


@dataclass(frozen=True)
class UsageRecord:
    """One model call.  ``cost_microdollars`` of ``None`` means the cost is unknown."""

    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    cost_microdollars: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str):
            raise TypeError(f"model must be a str, got {type(self.model).__name__}")
        if not self.model.strip():
            raise ValueError("model must not be empty")
        _check_count("input_tokens", self.input_tokens)
        _check_count("output_tokens", self.output_tokens)
        _check_count("cached_input_tokens", self.cached_input_tokens)
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError("cached_input_tokens must not exceed input_tokens")
        if self.cost_microdollars is not None:
            _check_count("cost_microdollars", self.cost_microdollars)

    @property
    def has_known_cost(self) -> bool:
        return self.cost_microdollars is not None


def usage_record_from_mapping(data: Mapping[str, object]) -> UsageRecord:
    """Build a :class:`UsageRecord` from a mapping, rejecting missing or unknown keys."""
    if not isinstance(data, Mapping):
        raise TypeError(f"usage record must be a mapping, got {type(data).__name__}")
    keys = set(data.keys())
    unknown = keys - _RECORD_KEYS
    if unknown:
        raise ValueError(f"unknown usage record keys: {sorted(map(str, unknown))}")
    missing = {"model", "input_tokens", "output_tokens"} - keys
    if missing:
        raise ValueError(f"usage record is missing keys: {sorted(missing)}")
    return UsageRecord(
        model=data["model"],  # type: ignore[arg-type]
        input_tokens=data["input_tokens"],  # type: ignore[arg-type]
        output_tokens=data["output_tokens"],  # type: ignore[arg-type]
        cached_input_tokens=data.get("cached_input_tokens", 0),  # type: ignore[arg-type]
        cost_microdollars=data.get("cost_microdollars"),  # type: ignore[arg-type]
    )


@dataclass(frozen=True)
class ModelUsage:
    """Totals for one model.  Costs cover known-cost records only."""

    model: str
    record_count: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    known_cost_microdollars: int
    unknown_cost_records: int

    @property
    def cache_hit_ratio(self) -> Fraction | None:
        return cache_hit_ratio(self.cached_input_tokens, self.input_tokens)


@dataclass(frozen=True)
class UsageSummary:
    """Per-model totals sorted by model name, plus overall totals."""

    models: tuple[ModelUsage, ...] = field(default_factory=tuple)

    @property
    def record_count(self) -> int:
        return sum(m.record_count for m in self.models)

    @property
    def input_tokens(self) -> int:
        return sum(m.input_tokens for m in self.models)

    @property
    def output_tokens(self) -> int:
        return sum(m.output_tokens for m in self.models)

    @property
    def cached_input_tokens(self) -> int:
        return sum(m.cached_input_tokens for m in self.models)

    @property
    def known_cost_microdollars(self) -> int:
        return sum(m.known_cost_microdollars for m in self.models)

    @property
    def unknown_cost_records(self) -> int:
        return sum(m.unknown_cost_records for m in self.models)

    @property
    def cache_hit_ratio(self) -> Fraction | None:
        return cache_hit_ratio(self.cached_input_tokens, self.input_tokens)


def aggregate_usage(records: Iterable[UsageRecord]) -> UsageSummary:
    """Group ``records`` by model and total them exactly.

    Every item must be a :class:`UsageRecord`; anything else raises
    ``TypeError``.  An empty iterable gives an empty summary.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of UsageRecord")
    grouped: dict[str, list[int]] = {}
    for record in records:
        if not isinstance(record, UsageRecord):
            raise TypeError(f"every record must be a UsageRecord, got {type(record).__name__}")
        totals = grouped.setdefault(record.model, [0, 0, 0, 0, 0, 0])
        totals[0] += 1
        totals[1] += record.input_tokens
        totals[2] += record.output_tokens
        totals[3] += record.cached_input_tokens
        if record.has_known_cost:
            totals[4] += record.cost_microdollars  # type: ignore[operator]
        else:
            totals[5] += 1
    models = tuple(
        ModelUsage(
            model=name,
            record_count=t[0],
            input_tokens=t[1],
            output_tokens=t[2],
            cached_input_tokens=t[3],
            known_cost_microdollars=t[4],
            unknown_cost_records=t[5],
        )
        for name, t in sorted(grouped.items())
    )
    return UsageSummary(models=models)
