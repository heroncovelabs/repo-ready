"""Aggregate model token usage records into exact cost and cache totals.

Pure standard library (variant d28c-241).  :func:`aggregate_usage` takes an
iterable of :class:`UsageRecord` objects (or mappings accepted by
:func:`parse_record`) and a price table mapping model names to
:class:`ModelPrice`, and returns a :class:`UsageReport`.

Costs are exact integers in microdollars (millionths of a US dollar).  Prices
are integer microdollars per million tokens, so a record's exact cost is
``tokens * rate / 1_000_000``.  Cached input tokens are a subset of input
tokens: they are billed at the cached rate and the remaining input tokens at
the input rate.  Exact numerators are summed first and rounded half up to
whole microdollars once per aggregate, so no per-record rounding error
accumulates.  Because the grand total is rounded from the exact sum, it can
differ from the sum of the rounded per-model costs by less than one
microdollar per model.

Records for models missing from the price table are still counted in the
token totals, but their cost is isolated: the model's ``cost_micro_usd`` is
``None``, the model is listed in ``unknown_cost_models`` and it contributes
nothing to ``priced_cost_micro_usd``.

Per-model summaries are ordered by model name, so the report does not depend
on record order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

TOKENS_PER_PRICE_UNIT = 1_000_000

_RECORD_FIELDS = ("model", "input_tokens", "output_tokens", "cached_input_tokens")
_REQUIRED_RECORD_FIELDS = frozenset({"model", "input_tokens", "output_tokens"})


class TokenMeterError(ValueError):
    """Raised when a usage record or price table is malformed."""


def _check_count(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TokenMeterError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise TokenMeterError(f"{name} must be non-negative, got {value}")
    return value


def _check_model(value: object) -> str:
    if not isinstance(value, str):
        raise TokenMeterError(f"model must be a str, got {type(value).__name__}")
    if not value or value != value.strip():
        raise TokenMeterError(
            f"model must be non-empty without surrounding whitespace, got {value!r}"
        )
    return value


def _round_micro_usd(numerator: int) -> int:
    """Round an exact ``micro_usd * TOKENS_PER_PRICE_UNIT`` value half up."""
    return (numerator + TOKENS_PER_PRICE_UNIT // 2) // TOKENS_PER_PRICE_UNIT


def _ratio(cached: int, total: int) -> float:
    return cached / total if total else 0.0


@dataclass(frozen=True)
class ModelPrice:
    """Integer microdollar rates per million tokens for one model."""

    input_micro_usd_per_mtok: int
    output_micro_usd_per_mtok: int
    cached_input_micro_usd_per_mtok: int

    def __post_init__(self) -> None:
        _check_count(self.input_micro_usd_per_mtok, "input_micro_usd_per_mtok")
        _check_count(self.output_micro_usd_per_mtok, "output_micro_usd_per_mtok")
        _check_count(
            self.cached_input_micro_usd_per_mtok, "cached_input_micro_usd_per_mtok"
        )


@dataclass(frozen=True)
class UsageRecord:
    """Token counts for one model call; cached input is part of input."""

    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0

    def __post_init__(self) -> None:
        _check_model(self.model)
        _check_count(self.input_tokens, "input_tokens")
        _check_count(self.output_tokens, "output_tokens")
        _check_count(self.cached_input_tokens, "cached_input_tokens")
        if self.cached_input_tokens > self.input_tokens:
            raise TokenMeterError(
                f"cached_input_tokens ({self.cached_input_tokens}) exceeds "
                f"input_tokens ({self.input_tokens})"
            )


@dataclass(frozen=True)
class ModelUsage:
    """Totals for one model; ``cost_micro_usd`` is ``None`` when unpriced."""

    model: str
    record_count: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cost_micro_usd: int | None

    @property
    def cache_hit_ratio(self) -> float:
        return _ratio(self.cached_input_tokens, self.input_tokens)


@dataclass(frozen=True)
class UsageReport:
    """Totals across all records, with per-model summaries sorted by model."""

    models: tuple[ModelUsage, ...]
    record_count: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    priced_cost_micro_usd: int
    unknown_cost_models: tuple[str, ...]

    @property
    def cache_hit_ratio(self) -> float:
        return _ratio(self.cached_input_tokens, self.input_tokens)


def parse_record(raw: Mapping[str, object]) -> UsageRecord:
    """Build a :class:`UsageRecord` from a mapping, rejecting unknown keys."""
    if not isinstance(raw, Mapping):
        raise TokenMeterError(f"record must be a mapping, got {type(raw).__name__}")
    unknown = sorted(str(key) for key in raw if key not in _RECORD_FIELDS)
    if unknown:
        raise TokenMeterError(f"record has unknown fields: {', '.join(unknown)}")
    missing = sorted(_REQUIRED_RECORD_FIELDS - raw.keys())
    if missing:
        raise TokenMeterError(f"record is missing fields: {', '.join(missing)}")
    return UsageRecord(
        model=raw["model"],  # type: ignore[arg-type]
        input_tokens=raw["input_tokens"],  # type: ignore[arg-type]
        output_tokens=raw["output_tokens"],  # type: ignore[arg-type]
        cached_input_tokens=raw.get("cached_input_tokens", 0),  # type: ignore[arg-type]
    )


def _check_prices(prices: Mapping[str, ModelPrice]) -> None:
    if not isinstance(prices, Mapping):
        raise TokenMeterError(f"prices must be a mapping, got {type(prices).__name__}")
    for model, price in prices.items():
        _check_model(model)
        if not isinstance(price, ModelPrice):
            raise TokenMeterError(
                f"price for {model!r} must be a ModelPrice, got {type(price).__name__}"
            )


def _cost_numerator(record: UsageRecord, price: ModelPrice) -> int:
    uncached = record.input_tokens - record.cached_input_tokens
    return (
        uncached * price.input_micro_usd_per_mtok
        + record.cached_input_tokens * price.cached_input_micro_usd_per_mtok
        + record.output_tokens * price.output_micro_usd_per_mtok
    )


def aggregate_usage(
    records: Iterable[UsageRecord | Mapping[str, object]],
    prices: Mapping[str, ModelPrice],
) -> UsageReport:
    """Aggregate ``records`` per model and overall, priced with ``prices``."""
    _check_prices(prices)
    if isinstance(records, (str, bytes, Mapping)):
        raise TokenMeterError("records must be an iterable of records")

    grouped: dict[str, list[UsageRecord]] = {}
    for index, raw in enumerate(records):
        try:
            record = raw if isinstance(raw, UsageRecord) else parse_record(raw)
        except TokenMeterError as exc:
            raise TokenMeterError(f"record {index}: {exc}") from None
        grouped.setdefault(record.model, []).append(record)

    models: list[ModelUsage] = []
    priced_numerator = 0
    for model in sorted(grouped):
        group = grouped[model]
        price = prices.get(model)
        cost: int | None = None
        if price is not None:
            numerator = sum(_cost_numerator(record, price) for record in group)
            priced_numerator += numerator
            cost = _round_micro_usd(numerator)
        models.append(
            ModelUsage(
                model=model,
                record_count=len(group),
                input_tokens=sum(record.input_tokens for record in group),
                output_tokens=sum(record.output_tokens for record in group),
                cached_input_tokens=sum(record.cached_input_tokens for record in group),
                cost_micro_usd=cost,
            )
        )

    return UsageReport(
        models=tuple(models),
        record_count=sum(usage.record_count for usage in models),
        input_tokens=sum(usage.input_tokens for usage in models),
        output_tokens=sum(usage.output_tokens for usage in models),
        cached_input_tokens=sum(usage.cached_input_tokens for usage in models),
        priced_cost_micro_usd=_round_micro_usd(priced_numerator),
        unknown_cost_models=tuple(
            usage.model for usage in models if usage.cost_micro_usd is None
        ),
    )
