"""Aggregate model token usage records (token_meter, variant d28c-001).

Each raw record is a mapping with a ``model`` (non-empty string), integer
``input_tokens``, ``output_tokens`` and ``cache_read_tokens`` counts (all
non-negative) and a ``cost_microdollars`` value that is either a non-negative
integer or ``None`` when the cost is unknown::

    {"model": "m-large", "input_tokens": 900, "output_tokens": 120,
     "cache_read_tokens": 100, "cost_microdollars": 4200}

``input_tokens`` counts uncached prompt tokens only, so the cache-hit ratio is
``cache_read_tokens / (input_tokens + cache_read_tokens)`` and ``0.0`` when no
prompt tokens were seen.

``aggregate_usage`` validates every record strictly and raises
:class:`TokenMeterError` on the first malformed one.  Costs are summed as exact
integers; records with an unknown cost still contribute their tokens but are
isolated from the cost total and counted separately.  Per-model results are
sorted by model name, so output is independent of input ordering.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_read_tokens")
COST_FIELD = "cost_microdollars"
REQUIRED_FIELDS = frozenset({"model", *TOKEN_FIELDS})
ALLOWED_FIELDS = REQUIRED_FIELDS | {COST_FIELD}


class TokenMeterError(ValueError):
    """Raised when a usage record is malformed."""


def _check_count(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TokenMeterError(f"{name} must be an integer")
    if value < 0:
        raise TokenMeterError(f"{name} must be non-negative")


@dataclass(frozen=True)
class UsageRecord:
    """One validated model usage record; ``None`` cost means unknown."""

    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cost_microdollars: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise TokenMeterError("model must be a non-empty string")
        for name in TOKEN_FIELDS:
            _check_count(name, getattr(self, name))
        if self.cost_microdollars is not None:
            _check_count(COST_FIELD, self.cost_microdollars)


@dataclass(frozen=True)
class ModelUsage:
    """Aggregated usage for one model.

    ``cost_microdollars`` sums only records with a known cost;
    ``unknown_cost_records`` counts the rest.
    """

    model: str
    record_count: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cost_microdollars: int
    unknown_cost_records: int
    cache_hit_ratio: float


@dataclass(frozen=True)
class UsageReport:
    """Result of :func:`aggregate_usage`.

    ``models`` is sorted by model name and ``unknown_cost_models`` lists, in
    sorted order, every model with at least one unknown-cost record.
    """

    models: tuple[ModelUsage, ...]
    record_count: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cost_microdollars: int
    unknown_cost_records: int
    unknown_cost_models: tuple[str, ...]
    cache_hit_ratio: float


def cache_hit_ratio(input_tokens: int, cache_read_tokens: int) -> float:
    """Return the share of prompt tokens served from cache (``0.0`` if none)."""
    _check_count("input_tokens", input_tokens)
    _check_count("cache_read_tokens", cache_read_tokens)
    prompt_tokens = input_tokens + cache_read_tokens
    if prompt_tokens == 0:
        return 0.0
    return cache_read_tokens / prompt_tokens


def parse_usage_record(raw: Mapping[str, Any]) -> UsageRecord:
    """Validate ``raw`` and convert it into a :class:`UsageRecord`."""
    if not isinstance(raw, Mapping):
        raise TokenMeterError("record must be a mapping")
    missing = REQUIRED_FIELDS - raw.keys()
    if missing:
        raise TokenMeterError(f"missing fields: {', '.join(sorted(missing))}")
    unknown = raw.keys() - ALLOWED_FIELDS
    if unknown:
        raise TokenMeterError(
            f"unknown fields: {', '.join(sorted(map(str, unknown)))}"
        )
    return UsageRecord(
        model=raw["model"],
        input_tokens=raw["input_tokens"],
        output_tokens=raw["output_tokens"],
        cache_read_tokens=raw["cache_read_tokens"],
        cost_microdollars=raw.get(COST_FIELD),
    )


def _summarize(model: str, records: list[UsageRecord]) -> ModelUsage:
    input_tokens = sum(r.input_tokens for r in records)
    cache_read_tokens = sum(r.cache_read_tokens for r in records)
    return ModelUsage(
        model=model,
        record_count=len(records),
        input_tokens=input_tokens,
        output_tokens=sum(r.output_tokens for r in records),
        cache_read_tokens=cache_read_tokens,
        cost_microdollars=sum(
            r.cost_microdollars for r in records if r.cost_microdollars is not None
        ),
        unknown_cost_records=sum(1 for r in records if r.cost_microdollars is None),
        cache_hit_ratio=cache_hit_ratio(input_tokens, cache_read_tokens),
    )


def aggregate_usage(
    records: Iterable[Mapping[str, Any] | UsageRecord],
) -> UsageReport:
    """Aggregate ``records`` per model and overall.

    Raw mappings are validated with :func:`parse_usage_record`; the first
    malformed record raises :class:`TokenMeterError` naming its index.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise TokenMeterError("records must be an iterable of records")
    by_model: dict[str, list[UsageRecord]] = {}
    for index, raw in enumerate(records):
        try:
            record = raw if isinstance(raw, UsageRecord) else parse_usage_record(raw)
        except TokenMeterError as exc:
            raise TokenMeterError(f"record {index}: {exc}") from None
        by_model.setdefault(record.model, []).append(record)

    models = tuple(_summarize(name, by_model[name]) for name in sorted(by_model))
    input_tokens = sum(m.input_tokens for m in models)
    cache_read_tokens = sum(m.cache_read_tokens for m in models)
    return UsageReport(
        models=models,
        record_count=sum(m.record_count for m in models),
        input_tokens=input_tokens,
        output_tokens=sum(m.output_tokens for m in models),
        cache_read_tokens=cache_read_tokens,
        cost_microdollars=sum(m.cost_microdollars for m in models),
        unknown_cost_records=sum(m.unknown_cost_records for m in models),
        unknown_cost_models=tuple(
            m.model for m in models if m.unknown_cost_records
        ),
        cache_hit_ratio=cache_hit_ratio(input_tokens, cache_read_tokens),
    )
