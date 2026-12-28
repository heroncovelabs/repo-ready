"""Exact token-usage metering for model calls (variant d28c-141).

Each usage record is a mapping with a ``model`` (non-empty string) and three
non-negative integer token counts::

    {"model": "m-large", "input_tokens": 1200,
     "cached_input_tokens": 200, "output_tokens": 300}

``input_tokens`` is the total prompt size; ``cached_input_tokens`` is the part
of it served from the prompt cache and must not exceed ``input_tokens``.

Prices are integer microdollars per million tokens, so all arithmetic stays in
integers.  A model's cost is its summed ``tokens * rate`` divided by one
million, rounded half up once per model.  Records for models with no price are
isolated: their tokens are still reported, but their cost is ``None`` and they
never contribute to the priced total.

Malformed records and prices raise :class:`TokenMeterError`.  Output is sorted
by model name and independent of input ordering.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

TOKENS_PER_RATE_UNIT = 1_000_000
RECORD_FIELDS = frozenset(
    {"model", "input_tokens", "cached_input_tokens", "output_tokens"}
)


class TokenMeterError(ValueError):
    """Raised when a usage record or price table is malformed."""


@dataclass(frozen=True)
class UsageRecord:
    """Token counts for a single model call."""

    model: str
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise TokenMeterError("model must be a non-empty string")
        for name in ("input_tokens", "cached_input_tokens", "output_tokens"):
            _require_non_negative_int(name, getattr(self, name))
        if self.cached_input_tokens > self.input_tokens:
            raise TokenMeterError("cached_input_tokens exceeds input_tokens")


@dataclass(frozen=True)
class ModelPrice:
    """Integer microdollar rates per million tokens for one model."""

    input_rate: int
    cached_input_rate: int
    output_rate: int

    def __post_init__(self) -> None:
        for name in ("input_rate", "cached_input_rate", "output_rate"):
            _require_non_negative_int(name, getattr(self, name))


@dataclass(frozen=True)
class ModelUsage:
    """Aggregated usage for one model; ``cost_microdollars`` is ``None`` if unpriced."""

    model: str
    records: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cache_hit_ratio: float
    cost_microdollars: int | None


@dataclass(frozen=True)
class MeterReport:
    """Result of :func:`meter_usage`.

    ``models`` is sorted by model name.  ``unknown_models`` lists, in sorted
    order, the models without a price; their usage is excluded from
    ``total_cost_microdollars``.
    """

    models: tuple[ModelUsage, ...]
    unknown_models: tuple[str, ...]
    record_count: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cache_hit_ratio: float
    total_cost_microdollars: int


def parse_record(raw: Mapping[str, Any]) -> UsageRecord:
    """Validate a raw mapping and build a :class:`UsageRecord`."""
    if not isinstance(raw, Mapping):
        raise TokenMeterError("record must be a mapping")
    keys = set(raw)
    missing = RECORD_FIELDS - keys
    if missing:
        raise TokenMeterError(f"record missing fields: {', '.join(sorted(missing))}")
    extra = keys - RECORD_FIELDS
    if extra:
        names = ", ".join(sorted(str(key) for key in extra))
        raise TokenMeterError(f"record has unknown fields: {names}")
    return UsageRecord(
        model=raw["model"],
        input_tokens=raw["input_tokens"],
        cached_input_tokens=raw["cached_input_tokens"],
        output_tokens=raw["output_tokens"],
    )


def cache_hit_ratio(cached_input_tokens: int, input_tokens: int) -> float:
    """Return the cached share of input tokens, or ``0.0`` when there is no input."""
    _require_non_negative_int("cached_input_tokens", cached_input_tokens)
    _require_non_negative_int("input_tokens", input_tokens)
    if cached_input_tokens > input_tokens:
        raise TokenMeterError("cached_input_tokens exceeds input_tokens")
    if input_tokens == 0:
        return 0.0
    return cached_input_tokens / input_tokens


def meter_usage(
    records: Iterable[UsageRecord | Mapping[str, Any]],
    prices: Mapping[str, ModelPrice],
) -> MeterReport:
    """Aggregate ``records`` per model and price them with ``prices``."""
    _validate_prices(prices)
    totals: dict[str, list[int]] = {}
    for item in records:
        record = item if isinstance(item, UsageRecord) else parse_record(item)
        bucket = totals.setdefault(record.model, [0, 0, 0, 0])
        bucket[0] += 1
        bucket[1] += record.input_tokens
        bucket[2] += record.cached_input_tokens
        bucket[3] += record.output_tokens

    models = tuple(
        _summarize(model, *totals[model], prices.get(model)) for model in sorted(totals)
    )
    input_tokens = sum(usage.input_tokens for usage in models)
    cached_input_tokens = sum(usage.cached_input_tokens for usage in models)
    return MeterReport(
        models=models,
        unknown_models=tuple(u.model for u in models if u.cost_microdollars is None),
        record_count=sum(usage.records for usage in models),
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=sum(usage.output_tokens for usage in models),
        cache_hit_ratio=cache_hit_ratio(cached_input_tokens, input_tokens),
        total_cost_microdollars=sum(
            u.cost_microdollars for u in models if u.cost_microdollars is not None
        ),
    )


def _summarize(
    model: str,
    records: int,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    price: ModelPrice | None,
) -> ModelUsage:
    cost: int | None = None
    if price is not None:
        scaled = (
            (input_tokens - cached_input_tokens) * price.input_rate
            + cached_input_tokens * price.cached_input_rate
            + output_tokens * price.output_rate
        )
        cost = (scaled + TOKENS_PER_RATE_UNIT // 2) // TOKENS_PER_RATE_UNIT
    return ModelUsage(
        model=model,
        records=records,
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        cache_hit_ratio=cache_hit_ratio(cached_input_tokens, input_tokens),
        cost_microdollars=cost,
    )


def _validate_prices(prices: Mapping[str, ModelPrice]) -> None:
    if not isinstance(prices, Mapping):
        raise TokenMeterError("prices must be a mapping")
    for model, price in prices.items():
        if not isinstance(model, str) or not model.strip():
            raise TokenMeterError("price model must be a non-empty string")
        if not isinstance(price, ModelPrice):
            raise TokenMeterError("price must be a ModelPrice")


def _require_non_negative_int(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TokenMeterError(f"{name} must be an integer")
    if value < 0:
        raise TokenMeterError(f"{name} must be non-negative")
