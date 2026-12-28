"""Aggregate model token usage into exact integer microdollar cost totals.

Prices are integer microdollars per million tokens, set separately for
uncached input, output and cache-read input tokens.  Each record's cost is
computed with integer arithmetic and rounded half-up to a whole microdollar
once, so totals are exact sums of per-record costs and never touch floats.

Records whose model has no price are isolated: their tokens are still
reported, but their cost is ``None`` and they never contribute to
``total_cost_microdollars``.  Per-model summaries are ordered by model name,
so identical input always yields an identical report.  Only the standard
library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "TOKENS_PER_PRICE_UNIT",
    "ModelPrice",
    "ModelUsage",
    "TokenMeterError",
    "UsageRecord",
    "UsageReport",
    "aggregate_usage",
    "parse_record",
    "record_cost_microdollars",
]

TOKENS_PER_PRICE_UNIT = 1_000_000
_RECORD_KEYS = frozenset({"model", "input_tokens", "output_tokens", "cache_read_tokens"})
_REQUIRED_KEYS = frozenset({"model", "input_tokens", "output_tokens"})


class TokenMeterError(ValueError):
    """Raised for malformed prices or usage records."""


def _check_count(name: str, value: object) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TokenMeterError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise TokenMeterError(f"{name} must be non-negative, got {value}")


def _check_model(value: object) -> None:
    if not isinstance(value, str):
        raise TokenMeterError(f"model must be a str, got {type(value).__name__}")
    if not value or value != value.strip():
        raise TokenMeterError(f"model must be non-empty without surrounding whitespace: {value!r}")


@dataclass(frozen=True)
class ModelPrice:
    """Integer microdollar prices per million tokens for one model."""

    input_per_mtok: int
    output_per_mtok: int
    cache_read_per_mtok: int = 0

    def __post_init__(self) -> None:
        _check_count("input_per_mtok", self.input_per_mtok)
        _check_count("output_per_mtok", self.output_per_mtok)
        _check_count("cache_read_per_mtok", self.cache_read_per_mtok)


@dataclass(frozen=True)
class UsageRecord:
    """Token counts for one model call; ``input_tokens`` excludes cache reads."""

    model: str
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0

    def __post_init__(self) -> None:
        _check_model(self.model)
        _check_count("input_tokens", self.input_tokens)
        _check_count("output_tokens", self.output_tokens)
        _check_count("cache_read_tokens", self.cache_read_tokens)


def _cache_hit_ratio(input_tokens: int, cache_read_tokens: int) -> float:
    prompt_tokens = input_tokens + cache_read_tokens
    return cache_read_tokens / prompt_tokens if prompt_tokens else 0.0


@dataclass(frozen=True)
class ModelUsage:
    """Summed usage for one model; ``cost_microdollars`` is ``None`` if unpriced."""

    model: str
    record_count: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cost_microdollars: int | None

    @property
    def cache_hit_ratio(self) -> float:
        """Share of prompt tokens served from cache, ``0.0`` with no prompt tokens."""
        return _cache_hit_ratio(self.input_tokens, self.cache_read_tokens)


@dataclass(frozen=True)
class UsageReport:
    """Per-model summaries sorted by model name plus priced-only cost total."""

    models: tuple[ModelUsage, ...]
    total_cost_microdollars: int

    @property
    def unknown_models(self) -> tuple[str, ...]:
        """Names of models without a price, in sorted order."""
        return tuple(usage.model for usage in self.models if usage.cost_microdollars is None)

    @property
    def cache_hit_ratio(self) -> float:
        """Share of prompt tokens served from cache across all models."""
        return _cache_hit_ratio(
            sum(usage.input_tokens for usage in self.models),
            sum(usage.cache_read_tokens for usage in self.models),
        )


def parse_record(raw: Mapping[str, object]) -> UsageRecord:
    """Build a :class:`UsageRecord` from a mapping, rejecting missing or unknown keys."""
    if not isinstance(raw, Mapping):
        raise TokenMeterError(f"record must be a mapping, got {type(raw).__name__}")
    missing = sorted(_REQUIRED_KEYS - raw.keys())
    if missing:
        raise TokenMeterError(f"record is missing keys: {', '.join(missing)}")
    unknown = sorted(str(key) for key in raw.keys() - _RECORD_KEYS)
    if unknown:
        raise TokenMeterError(f"record has unknown keys: {', '.join(unknown)}")
    return UsageRecord(
        model=raw["model"],  # type: ignore[arg-type]
        input_tokens=raw["input_tokens"],  # type: ignore[arg-type]
        output_tokens=raw["output_tokens"],  # type: ignore[arg-type]
        cache_read_tokens=raw.get("cache_read_tokens", 0),  # type: ignore[arg-type]
    )


def record_cost_microdollars(record: UsageRecord, price: ModelPrice) -> int:
    """Return the record's cost in whole microdollars, rounded half-up."""
    scaled = (
        record.input_tokens * price.input_per_mtok
        + record.output_tokens * price.output_per_mtok
        + record.cache_read_tokens * price.cache_read_per_mtok
    )
    return (scaled + TOKENS_PER_PRICE_UNIT // 2) // TOKENS_PER_PRICE_UNIT


def aggregate_usage(
    records: Iterable[UsageRecord | Mapping[str, object]],
    prices: Mapping[str, ModelPrice],
) -> UsageReport:
    """Sum records per model, costing only models present in ``prices``."""
    for model, price in prices.items():
        _check_model(model)
        if not isinstance(price, ModelPrice):
            raise TokenMeterError(f"price for {model!r} must be a ModelPrice")

    totals: dict[str, list[int]] = {}
    for raw in records:
        record = raw if isinstance(raw, UsageRecord) else parse_record(raw)
        price = prices.get(record.model)
        cost = record_cost_microdollars(record, price) if price is not None else 0
        bucket = totals.setdefault(record.model, [0, 0, 0, 0, 0])
        bucket[0] += 1
        bucket[1] += record.input_tokens
        bucket[2] += record.output_tokens
        bucket[3] += record.cache_read_tokens
        bucket[4] += cost

    models = tuple(
        ModelUsage(
            model=model,
            record_count=count,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cost_microdollars=cost if model in prices else None,
        )
        for model, (count, input_tokens, output_tokens, cache_read_tokens, cost) in sorted(
            totals.items()
        )
    )
    total = sum(usage.cost_microdollars or 0 for usage in models)
    return UsageReport(models=models, total_cost_microdollars=total)
