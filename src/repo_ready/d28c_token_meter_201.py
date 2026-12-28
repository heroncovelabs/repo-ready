"""Aggregate model token usage records into exact cost and cache summaries.

Variant d28c-201 of the token_meter utility. Prices are integer
microdollars per million tokens; each model's cost is computed from the
exact integer sum of ``tokens * rate`` and rounded half-up to whole
microdollars once, so totals never accumulate floating-point error.

Cached input tokens are a subset of input tokens: they are billed at the
cached rate and the remaining input tokens at the regular input rate.
Records for models absent from the price table are isolated as unknown
cost; they still contribute token counts but never a guessed price.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ModelPrice",
    "ModelUsage",
    "TokenMeterError",
    "UsageRecord",
    "UsageReport",
    "aggregate_usage",
    "parse_record",
]

TOKENS_PER_RATE_UNIT = 1_000_000

_REQUIRED_KEYS = frozenset({"model", "input_tokens", "output_tokens"})
_OPTIONAL_KEYS = frozenset({"cached_input_tokens"})


class TokenMeterError(ValueError):
    """Raised when a usage record or price table is malformed."""


def _require_count(name: str, value: object) -> int:
    # bool is an int subclass; reject it so True never counts as one token.
    if isinstance(value, bool) or not isinstance(value, int):
        raise TokenMeterError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise TokenMeterError(f"{name} must be non-negative, got {value}")
    return value


def _require_model(value: object) -> str:
    if not isinstance(value, str):
        raise TokenMeterError(f"model must be a str, got {type(value).__name__}")
    if not value.strip():
        raise TokenMeterError("model must be a non-empty string")
    return value


@dataclass(frozen=True)
class ModelPrice:
    """Rates in integer microdollars per million tokens."""

    input_rate: int
    output_rate: int
    cached_input_rate: int = 0

    def __post_init__(self) -> None:
        _require_count("input_rate", self.input_rate)
        _require_count("output_rate", self.output_rate)
        _require_count("cached_input_rate", self.cached_input_rate)


@dataclass(frozen=True)
class UsageRecord:
    """Token usage of a single model call."""

    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0

    def __post_init__(self) -> None:
        _require_model(self.model)
        _require_count("input_tokens", self.input_tokens)
        _require_count("output_tokens", self.output_tokens)
        _require_count("cached_input_tokens", self.cached_input_tokens)
        if self.cached_input_tokens > self.input_tokens:
            raise TokenMeterError(
                f"cached_input_tokens ({self.cached_input_tokens}) exceeds "
                f"input_tokens ({self.input_tokens})"
            )


def _cache_hit_ratio(cached_input_tokens: int, input_tokens: int) -> float | None:
    if input_tokens == 0:
        return None
    return cached_input_tokens / input_tokens


@dataclass(frozen=True)
class ModelUsage:
    """Aggregated usage of one model; ``cost_microdollars`` is None if unpriced."""

    model: str
    record_count: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_microdollars: int | None

    @property
    def cache_hit_ratio(self) -> float | None:
        """Share of input tokens served from cache, or None with no input."""
        return _cache_hit_ratio(self.cached_input_tokens, self.input_tokens)


@dataclass(frozen=True)
class UsageReport:
    """Per-model usage sorted by model name, with priced and unknown splits."""

    models: tuple[ModelUsage, ...]

    @property
    def priced(self) -> tuple[ModelUsage, ...]:
        return tuple(usage for usage in self.models if usage.cost_microdollars is not None)

    @property
    def unknown(self) -> tuple[ModelUsage, ...]:
        return tuple(usage for usage in self.models if usage.cost_microdollars is None)

    @property
    def unknown_models(self) -> tuple[str, ...]:
        return tuple(usage.model for usage in self.unknown)

    @property
    def total_cost_microdollars(self) -> int:
        """Sum of priced model costs; unknown-cost models are excluded."""
        return sum(
            usage.cost_microdollars
            for usage in self.models
            if usage.cost_microdollars is not None
        )

    @property
    def record_count(self) -> int:
        return sum(usage.record_count for usage in self.models)

    @property
    def input_tokens(self) -> int:
        return sum(usage.input_tokens for usage in self.models)

    @property
    def cached_input_tokens(self) -> int:
        return sum(usage.cached_input_tokens for usage in self.models)

    @property
    def output_tokens(self) -> int:
        return sum(usage.output_tokens for usage in self.models)

    @property
    def cache_hit_ratio(self) -> float | None:
        return _cache_hit_ratio(self.cached_input_tokens, self.input_tokens)


def parse_record(raw: object) -> UsageRecord:
    """Build a validated ``UsageRecord`` from a mapping with exact keys."""
    if not isinstance(raw, Mapping):
        raise TokenMeterError(f"record must be a mapping, got {type(raw).__name__}")
    keys = set(raw)
    missing = _REQUIRED_KEYS - keys
    if missing:
        raise TokenMeterError(f"record is missing keys: {', '.join(sorted(missing))}")
    unexpected = keys - _REQUIRED_KEYS - _OPTIONAL_KEYS
    if unexpected:
        names = ", ".join(sorted(str(key) for key in unexpected))
        raise TokenMeterError(f"record has unexpected keys: {names}")
    return UsageRecord(
        model=raw["model"],
        input_tokens=raw["input_tokens"],
        output_tokens=raw["output_tokens"],
        cached_input_tokens=raw.get("cached_input_tokens", 0),
    )


def _validate_prices(prices: Mapping[str, ModelPrice]) -> None:
    if not isinstance(prices, Mapping):
        raise TokenMeterError(f"prices must be a mapping, got {type(prices).__name__}")
    for model, price in prices.items():
        _require_model(model)
        if not isinstance(price, ModelPrice):
            raise TokenMeterError(
                f"price for {model!r} must be a ModelPrice, got {type(price).__name__}"
            )


def _round_half_up(numerator: int, denominator: int) -> int:
    return (2 * numerator + denominator) // (2 * denominator)


def aggregate_usage(
    records: Iterable[UsageRecord | Mapping[str, object]],
    prices: Mapping[str, ModelPrice],
) -> UsageReport:
    """Aggregate records per model; models without a price get unknown cost."""
    _validate_prices(prices)
    # model -> [record_count, input, cached_input, output, cost numerator]
    totals: dict[str, list[int]] = {}
    for index, raw in enumerate(records):
        try:
            record = raw if isinstance(raw, UsageRecord) else parse_record(raw)
        except TokenMeterError as exc:
            raise TokenMeterError(f"record {index}: {exc}") from None
        entry = totals.setdefault(record.model, [0, 0, 0, 0, 0])
        entry[0] += 1
        entry[1] += record.input_tokens
        entry[2] += record.cached_input_tokens
        entry[3] += record.output_tokens
        price = prices.get(record.model)
        if price is not None:
            uncached = record.input_tokens - record.cached_input_tokens
            entry[4] += (
                uncached * price.input_rate
                + record.cached_input_tokens * price.cached_input_rate
                + record.output_tokens * price.output_rate
            )

    models = tuple(
        ModelUsage(
            model=model,
            record_count=count,
            input_tokens=input_tokens,
            cached_input_tokens=cached,
            output_tokens=output_tokens,
            cost_microdollars=(
                _round_half_up(numerator, TOKENS_PER_RATE_UNIT) if model in prices else None
            ),
        )
        for model, (count, input_tokens, cached, output_tokens, numerator) in sorted(
            totals.items()
        )
    )
    return UsageReport(models=models)
