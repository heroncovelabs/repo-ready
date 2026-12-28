"""Aggregate model token usage records with exact integer costs.

Each usage record names a ``model`` and carries non-negative integer token
counts plus an optional cost in integer microdollars (millionths of a dollar)::

    {"model": "m-large", "input_tokens": 1200, "output_tokens": 300,
     "cached_input_tokens": 800, "cost_microdollars": 4150}

``summarize_usage`` groups records by model and reports token totals, the
cache-hit ratio (cached input tokens over input tokens) and exact integer
cost totals.  Records without a cost are never guessed at: they are counted
separately as unknown-cost records so known totals stay exact.  Malformed
records raise :class:`TokenMeterError`; output ordering is independent of
input ordering.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

_REQUIRED_FIELDS = frozenset({"model", "input_tokens", "output_tokens"})
_OPTIONAL_FIELDS = frozenset({"cached_input_tokens", "cost_microdollars"})


class TokenMeterError(ValueError):
    """Raised when a usage record is malformed."""


def _check_count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TokenMeterError(f"{name} must be an integer")
    if value < 0:
        raise TokenMeterError(f"{name} must be non-negative")
    return value


@dataclass(frozen=True)
class UsageRecord:
    """One validated token usage record.

    ``cost_microdollars`` is ``None`` when the cost of the call is unknown.
    """

    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    cost_microdollars: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise TokenMeterError("model must be a non-empty string")
        _check_count("input_tokens", self.input_tokens)
        _check_count("output_tokens", self.output_tokens)
        _check_count("cached_input_tokens", self.cached_input_tokens)
        if self.cached_input_tokens > self.input_tokens:
            raise TokenMeterError("cached_input_tokens must not exceed input_tokens")
        if self.cost_microdollars is not None:
            _check_count("cost_microdollars", self.cost_microdollars)


@dataclass(frozen=True)
class ModelUsage:
    """Aggregated usage for one model."""

    model: str
    record_count: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cache_hit_ratio: float
    known_cost_microdollars: int
    unknown_cost_records: int


@dataclass(frozen=True)
class UsageSummary:
    """Result of :func:`summarize_usage`.

    ``models`` is sorted by model name.  ``total_cost_microdollars`` sums
    known costs only; ``unknown_cost_models`` lists, sorted, every model with
    at least one record whose cost is unknown.
    """

    models: tuple[ModelUsage, ...]
    record_count: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cache_hit_ratio: float
    total_cost_microdollars: int
    unknown_cost_records: int
    unknown_cost_models: tuple[str, ...]


def cache_hit_ratio(cached_input_tokens: int, input_tokens: int) -> float:
    """Return ``cached / input``, or ``0.0`` when there were no input tokens."""
    _check_count("cached_input_tokens", cached_input_tokens)
    _check_count("input_tokens", input_tokens)
    if cached_input_tokens > input_tokens:
        raise TokenMeterError("cached_input_tokens must not exceed input_tokens")
    if input_tokens == 0:
        return 0.0
    return cached_input_tokens / input_tokens


def parse_record(raw: Mapping[str, Any]) -> UsageRecord:
    """Validate a mapping and convert it to a :class:`UsageRecord`.

    Missing required fields and unknown fields are rejected.
    """
    if not isinstance(raw, Mapping):
        raise TokenMeterError("record must be a mapping")
    keys = set(raw)
    missing = _REQUIRED_FIELDS - keys
    if missing:
        raise TokenMeterError(f"record is missing fields: {', '.join(sorted(missing))}")
    unknown = keys - _REQUIRED_FIELDS - _OPTIONAL_FIELDS
    if unknown:
        raise TokenMeterError(f"record has {len(unknown)} unknown field(s)")
    return UsageRecord(
        model=raw["model"],
        input_tokens=raw["input_tokens"],
        output_tokens=raw["output_tokens"],
        cached_input_tokens=raw.get("cached_input_tokens", 0),
        cost_microdollars=raw.get("cost_microdollars"),
    )


def _coerce(record: UsageRecord | Mapping[str, Any]) -> UsageRecord:
    if isinstance(record, UsageRecord):
        return record
    return parse_record(record)


def _aggregate(model: str, records: list[UsageRecord]) -> ModelUsage:
    input_tokens = sum(r.input_tokens for r in records)
    cached = sum(r.cached_input_tokens for r in records)
    return ModelUsage(
        model=model,
        record_count=len(records),
        input_tokens=input_tokens,
        output_tokens=sum(r.output_tokens for r in records),
        cached_input_tokens=cached,
        cache_hit_ratio=cache_hit_ratio(cached, input_tokens),
        known_cost_microdollars=sum(
            r.cost_microdollars for r in records if r.cost_microdollars is not None
        ),
        unknown_cost_records=sum(1 for r in records if r.cost_microdollars is None),
    )


def summarize_usage(
    records: Iterable[UsageRecord | Mapping[str, Any]],
) -> UsageSummary:
    """Aggregate ``records`` by model.

    Records may be :class:`UsageRecord` instances or mappings accepted by
    :func:`parse_record`.  Raises :class:`TokenMeterError` on the first
    malformed record, reporting its index.
    """
    by_model: dict[str, list[UsageRecord]] = {}
    for index, raw in enumerate(records):
        try:
            record = _coerce(raw)
        except TokenMeterError as exc:
            raise TokenMeterError(f"record {index}: {exc}") from None
        by_model.setdefault(record.model, []).append(record)

    models = tuple(_aggregate(name, by_model[name]) for name in sorted(by_model))
    input_tokens = sum(m.input_tokens for m in models)
    cached = sum(m.cached_input_tokens for m in models)
    return UsageSummary(
        models=models,
        record_count=sum(m.record_count for m in models),
        input_tokens=input_tokens,
        output_tokens=sum(m.output_tokens for m in models),
        cached_input_tokens=cached,
        cache_hit_ratio=cache_hit_ratio(cached, input_tokens),
        total_cost_microdollars=sum(m.known_cost_microdollars for m in models),
        unknown_cost_records=sum(m.unknown_cost_records for m in models),
        unknown_cost_models=tuple(m.model for m in models if m.unknown_cost_records),
    )
