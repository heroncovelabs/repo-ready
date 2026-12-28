"""Aggregate model token usage into exact integer microdollar cost totals.

Prices are integer microdollars per one million tokens, so every cost is
computed with integer arithmetic only. Each model's raw cost is summed exactly
and rounded half-up to whole microdollars once, at the model level; the grand
total is the sum of those per-model figures, so rows always reconcile.

Records for models without a price are never guessed at: they are reported
with ``cost_microdollars=None`` and listed in ``unknown_cost_models`` while
their tokens stay visible in the token totals.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

TOKENS_PER_PRICE_UNIT = 1_000_000

RECORD_FIELDS = frozenset({"model", "input_tokens", "cached_tokens", "output_tokens"})


class TokenMeterError(ValueError):
    """Raised when a usage record or price table is malformed."""


def _require_count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TokenMeterError(f"{name} must be an integer, got {type(value).__name__}")
    if value < 0:
        raise TokenMeterError(f"{name} must be non-negative, got {value}")
    return value


def _require_model(value: object) -> str:
    if not isinstance(value, str):
        raise TokenMeterError(f"model must be a string, got {type(value).__name__}")
    if not value.strip() or value != value.strip():
        raise TokenMeterError(f"model must be non-empty without surrounding whitespace: {value!r}")
    return value


@dataclass(frozen=True)
class ModelPrice:
    """Integer microdollars charged per one million tokens of each kind."""

    input_per_mtok: int
    cached_input_per_mtok: int
    output_per_mtok: int

    def __post_init__(self) -> None:
        _require_count(self.input_per_mtok, "input_per_mtok")
        _require_count(self.cached_input_per_mtok, "cached_input_per_mtok")
        _require_count(self.output_per_mtok, "output_per_mtok")


@dataclass(frozen=True)
class UsageRecord:
    """One model call; ``cached_tokens`` is the cache-hit subset of ``input_tokens``."""

    model: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        _require_model(self.model)
        _require_count(self.input_tokens, "input_tokens")
        _require_count(self.cached_tokens, "cached_tokens")
        _require_count(self.output_tokens, "output_tokens")
        if self.cached_tokens > self.input_tokens:
            raise TokenMeterError(
                f"cached_tokens ({self.cached_tokens}) exceeds input_tokens ({self.input_tokens})"
            )


@dataclass(frozen=True)
class ModelSummary:
    model: str
    record_count: int
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    cost_microdollars: int | None

    @property
    def cache_hit_ratio(self) -> float:
        return cache_hit_ratio(self.cached_tokens, self.input_tokens)


@dataclass(frozen=True)
class TokenMeterReport:
    models: tuple[ModelSummary, ...]
    total_cost_microdollars: int
    unknown_cost_models: tuple[str, ...]

    @property
    def record_count(self) -> int:
        return sum(summary.record_count for summary in self.models)

    @property
    def input_tokens(self) -> int:
        return sum(summary.input_tokens for summary in self.models)

    @property
    def cached_tokens(self) -> int:
        return sum(summary.cached_tokens for summary in self.models)

    @property
    def output_tokens(self) -> int:
        return sum(summary.output_tokens for summary in self.models)

    @property
    def cache_hit_ratio(self) -> float:
        return cache_hit_ratio(self.cached_tokens, self.input_tokens)


def cache_hit_ratio(cached_tokens: int, input_tokens: int) -> float:
    """Fraction of input tokens served from cache; 0.0 when there was no input."""
    _require_count(cached_tokens, "cached_tokens")
    _require_count(input_tokens, "input_tokens")
    if cached_tokens > input_tokens:
        raise TokenMeterError(
            f"cached_tokens ({cached_tokens}) exceeds input_tokens ({input_tokens})"
        )
    if input_tokens == 0:
        return 0.0
    return cached_tokens / input_tokens


def parse_record(raw: Mapping[str, object]) -> UsageRecord:
    """Build a record from a mapping with exactly the ``RECORD_FIELDS`` keys."""
    if not isinstance(raw, Mapping):
        raise TokenMeterError(f"record must be a mapping, got {type(raw).__name__}")
    keys = set(raw)
    missing = sorted(RECORD_FIELDS - keys, key=str)
    if missing:
        raise TokenMeterError(f"record is missing fields: {', '.join(missing)}")
    unexpected = sorted(keys - RECORD_FIELDS, key=str)
    if unexpected:
        raise TokenMeterError(f"record has unexpected fields: {', '.join(map(str, unexpected))}")
    return UsageRecord(
        model=raw["model"],  # type: ignore[arg-type]
        input_tokens=raw["input_tokens"],  # type: ignore[arg-type]
        cached_tokens=raw["cached_tokens"],  # type: ignore[arg-type]
        output_tokens=raw["output_tokens"],  # type: ignore[arg-type]
    )


def _raw_cost(record: UsageRecord, price: ModelPrice) -> int:
    """Cost in microdollars scaled by ``TOKENS_PER_PRICE_UNIT`` (exact)."""
    uncached = record.input_tokens - record.cached_tokens
    return (
        uncached * price.input_per_mtok
        + record.cached_tokens * price.cached_input_per_mtok
        + record.output_tokens * price.output_per_mtok
    )


def _round_half_up(scaled: int) -> int:
    return (scaled + TOKENS_PER_PRICE_UNIT // 2) // TOKENS_PER_PRICE_UNIT


def aggregate_usage(
    records: Iterable[UsageRecord | Mapping[str, object]],
    prices: Mapping[str, ModelPrice],
) -> TokenMeterReport:
    """Summarise records per model, sorted by model name."""
    if not isinstance(prices, Mapping):
        raise TokenMeterError(f"prices must be a mapping, got {type(prices).__name__}")
    for model, price in prices.items():
        _require_model(model)
        if not isinstance(price, ModelPrice):
            raise TokenMeterError(f"price for {model!r} must be a ModelPrice")

    totals: dict[str, list[int]] = {}
    for index, item in enumerate(records):
        try:
            record = item if isinstance(item, UsageRecord) else parse_record(item)
        except TokenMeterError as exc:
            raise TokenMeterError(f"record {index}: {exc}") from None
        price = prices.get(record.model)
        raw_cost = _raw_cost(record, price) if price is not None else 0
        bucket = totals.setdefault(record.model, [0, 0, 0, 0, 0])
        bucket[0] += 1
        bucket[1] += record.input_tokens
        bucket[2] += record.cached_tokens
        bucket[3] += record.output_tokens
        bucket[4] += raw_cost

    summaries = tuple(
        ModelSummary(
            model=model,
            record_count=count,
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            output_tokens=output_tokens,
            cost_microdollars=_round_half_up(raw_cost) if model in prices else None,
        )
        for model, (count, input_tokens, cached_tokens, output_tokens, raw_cost) in sorted(
            totals.items()
        )
    )
    return TokenMeterReport(
        models=summaries,
        total_cost_microdollars=sum(
            summary.cost_microdollars
            for summary in summaries
            if summary.cost_microdollars is not None
        ),
        unknown_cost_models=tuple(
            summary.model for summary in summaries if summary.cost_microdollars is None
        ),
    )
