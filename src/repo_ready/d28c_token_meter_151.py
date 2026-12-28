"""Aggregate model token usage into exact integer microdollar totals.

Prices are integer microdollars per million tokens, so every cost is computed
with integer arithmetic and rounded half-up exactly once per model. Records for
models without a price are isolated in ``MeterReport.unknown`` and never
contribute to cost totals. All output is sorted by model name.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

TOKENS_PER_PRICE_UNIT = 1_000_000

_REQUIRED_KEYS = frozenset({"model", "input_tokens", "output_tokens"})
_OPTIONAL_KEYS = frozenset({"cached_input_tokens"})


class TokenMeterError(ValueError):
    """Raised when a price or usage record is malformed."""


def _require_count(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TokenMeterError(f"{field} must be an int, got {type(value).__name__}")
    if value < 0:
        raise TokenMeterError(f"{field} must be >= 0, got {value}")
    return value


def _require_model(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TokenMeterError("model must be a non-empty string")
    if value != value.strip():
        raise TokenMeterError(f"model must not have surrounding whitespace: {value!r}")
    return value


@dataclass(frozen=True)
class ModelPrice:
    """Integer microdollar rates per million tokens."""

    input_per_mtok: int
    output_per_mtok: int
    cached_input_per_mtok: int = 0

    def __post_init__(self) -> None:
        _require_count(self.input_per_mtok, "input_per_mtok")
        _require_count(self.output_per_mtok, "output_per_mtok")
        _require_count(self.cached_input_per_mtok, "cached_input_per_mtok")


@dataclass(frozen=True)
class UsageRecord:
    """One model call. ``cached_input_tokens`` is a subset of ``input_tokens``."""

    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0

    def __post_init__(self) -> None:
        _require_model(self.model)
        _require_count(self.input_tokens, "input_tokens")
        _require_count(self.output_tokens, "output_tokens")
        _require_count(self.cached_input_tokens, "cached_input_tokens")
        if self.cached_input_tokens > self.input_tokens:
            raise TokenMeterError(
                f"cached_input_tokens ({self.cached_input_tokens}) exceeds "
                f"input_tokens ({self.input_tokens})"
            )


@dataclass(frozen=True)
class ModelUsage:
    """Token totals for one model; ``cost_micros`` is None when unpriced."""

    model: str
    records: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_micros: int | None

    @property
    def cache_hit_ratio(self) -> float:
        return _ratio(self.cached_input_tokens, self.input_tokens)


@dataclass(frozen=True)
class MeterReport:
    """Priced and unknown-cost usage, each sorted by model name."""

    priced: tuple[ModelUsage, ...]
    unknown: tuple[ModelUsage, ...]

    @property
    def total_cost_micros(self) -> int:
        return sum(usage.cost_micros or 0 for usage in self.priced)

    @property
    def unknown_models(self) -> tuple[str, ...]:
        return tuple(usage.model for usage in self.unknown)

    @property
    def cache_hit_ratio(self) -> float:
        """Cache-hit ratio across all records, priced and unknown."""
        usages = self.priced + self.unknown
        cached = sum(usage.cached_input_tokens for usage in usages)
        total = sum(usage.input_tokens for usage in usages)
        return _ratio(cached, total)


def _ratio(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def parse_record(raw: Mapping[str, Any]) -> UsageRecord:
    """Build a ``UsageRecord`` from a mapping, rejecting missing or unknown keys."""
    if not isinstance(raw, Mapping):
        raise TokenMeterError(f"record must be a mapping, got {type(raw).__name__}")
    missing = _REQUIRED_KEYS - raw.keys()
    if missing:
        raise TokenMeterError(f"record missing keys: {', '.join(sorted(missing))}")
    unknown = raw.keys() - _REQUIRED_KEYS - _OPTIONAL_KEYS
    if unknown:
        raise TokenMeterError(f"record has unknown keys: {', '.join(sorted(map(str, unknown)))}")
    return UsageRecord(
        model=raw["model"],
        input_tokens=raw["input_tokens"],
        output_tokens=raw["output_tokens"],
        cached_input_tokens=raw.get("cached_input_tokens", 0),
    )


def cost_micros(
    price: ModelPrice, input_tokens: int, cached_input_tokens: int, output_tokens: int
) -> int:
    """Exact cost in microdollars, rounded half-up to a whole microdollar."""
    scaled = (
        (input_tokens - cached_input_tokens) * price.input_per_mtok
        + cached_input_tokens * price.cached_input_per_mtok
        + output_tokens * price.output_per_mtok
    )
    return (scaled + TOKENS_PER_PRICE_UNIT // 2) // TOKENS_PER_PRICE_UNIT


def aggregate_usage(
    records: Iterable[UsageRecord | Mapping[str, Any]],
    prices: Mapping[str, ModelPrice],
) -> MeterReport:
    """Aggregate records per model, isolating models absent from ``prices``."""
    for model, price in prices.items():
        _require_model(model)
        if not isinstance(price, ModelPrice):
            raise TokenMeterError(f"price for {model!r} must be a ModelPrice")

    totals: dict[str, list[int]] = {}
    for index, raw in enumerate(records):
        try:
            record = raw if isinstance(raw, UsageRecord) else parse_record(raw)
        except TokenMeterError as exc:
            raise TokenMeterError(f"record {index}: {exc}") from None
        bucket = totals.setdefault(record.model, [0, 0, 0, 0])
        bucket[0] += 1
        bucket[1] += record.input_tokens
        bucket[2] += record.cached_input_tokens
        bucket[3] += record.output_tokens

    priced: list[ModelUsage] = []
    unknown: list[ModelUsage] = []
    for model in sorted(totals):
        count, input_tokens, cached, output_tokens = totals[model]
        price = prices.get(model)
        usage = ModelUsage(
            model=model,
            records=count,
            input_tokens=input_tokens,
            cached_input_tokens=cached,
            output_tokens=output_tokens,
            cost_micros=(
                None
                if price is None
                else cost_micros(price, input_tokens, cached, output_tokens)
            ),
        )
        (unknown if price is None else priced).append(usage)
    return MeterReport(priced=tuple(priced), unknown=tuple(unknown))
