"""Aggregate model token usage into exact integer microdollar totals.

Inputs
------
:class:`UsageRecord` describes one model call: the model name, the input
tokens (of which ``cached_input_tokens`` were served from the prompt cache)
and the output tokens.  :class:`TokenPrice` gives a model's prices as integer
microdollars per million tokens for uncached input, cached input and output.

Model
-----
Records are grouped per model.  For a priced model::

    numerator = (input - cached) * input_price
                + cached * cached_input_price
                + output * output_price
    cost_microdollars = round_half_up(numerator / 1_000_000)

The division is done once per model with integer arithmetic, so costs are
exact and deterministic.  The report total is the sum of the per-model costs.

Records for models without a price are isolated: their tokens are reported
in :attr:`UsageReport.unknown` with ``cost_microdollars`` of ``None`` and never
contribute to the total.  Cache-hit ratios are exact :class:`fractions.Fraction`
values, or ``None`` when there were no input tokens.  Models are always listed
in ascending name order.  Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "ModelUsage",
    "TokenPrice",
    "UsageRecord",
    "UsageReport",
    "aggregate_usage",
    "parse_usage_record",
]

_PER_MILLION = 1_000_000
_REQUIRED_KEYS = frozenset({"model", "input_tokens", "output_tokens"})
_OPTIONAL_KEYS = frozenset({"cached_input_tokens"})


def _check_count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _check_model(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"model must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("model must be a non-empty string")
    return value


@dataclass(frozen=True)
class TokenPrice:
    """Prices in integer microdollars per million tokens."""

    input_per_mtok: int
    cached_input_per_mtok: int
    output_per_mtok: int

    def __post_init__(self) -> None:
        _check_count("input_per_mtok", self.input_per_mtok)
        _check_count("cached_input_per_mtok", self.cached_input_per_mtok)
        _check_count("output_per_mtok", self.output_per_mtok)


@dataclass(frozen=True)
class UsageRecord:
    """Token usage of a single model call."""

    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0

    def __post_init__(self) -> None:
        _check_model(self.model)
        _check_count("input_tokens", self.input_tokens)
        _check_count("output_tokens", self.output_tokens)
        _check_count("cached_input_tokens", self.cached_input_tokens)
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError(
                f"cached_input_tokens ({self.cached_input_tokens}) exceeds "
                f"input_tokens ({self.input_tokens})"
            )


@dataclass(frozen=True)
class ModelUsage:
    """Aggregated usage of one model; ``cost_microdollars`` is ``None`` if unpriced."""

    model: str
    records: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_microdollars: int | None

    @property
    def cache_hit_ratio(self) -> Fraction | None:
        return _ratio(self.cached_input_tokens, self.input_tokens)


@dataclass(frozen=True)
class UsageReport:
    """Per-model usage split into priced and unknown-cost models."""

    priced: tuple[ModelUsage, ...]
    unknown: tuple[ModelUsage, ...]

    @property
    def total_cost_microdollars(self) -> int:
        return sum(usage.cost_microdollars or 0 for usage in self.priced)

    @property
    def unknown_models(self) -> tuple[str, ...]:
        return tuple(usage.model for usage in self.unknown)

    @property
    def cache_hit_ratio(self) -> Fraction | None:
        """Overall cache-hit ratio across priced and unknown-cost models."""
        usages = self.priced + self.unknown
        cached = sum(usage.cached_input_tokens for usage in usages)
        total = sum(usage.input_tokens for usage in usages)
        return _ratio(cached, total)


def _ratio(numerator: int, denominator: int) -> Fraction | None:
    return Fraction(numerator, denominator) if denominator else None


def _cost_microdollars(
    input_tokens: int, cached_input_tokens: int, output_tokens: int, price: TokenPrice
) -> int:
    numerator = (
        (input_tokens - cached_input_tokens) * price.input_per_mtok
        + cached_input_tokens * price.cached_input_per_mtok
        + output_tokens * price.output_per_mtok
    )
    return (numerator + _PER_MILLION // 2) // _PER_MILLION


def parse_usage_record(raw: Mapping[str, object]) -> UsageRecord:
    """Build a :class:`UsageRecord` from a mapping, rejecting missing or unknown keys."""
    if not isinstance(raw, Mapping):
        raise TypeError(f"usage record must be a mapping, got {type(raw).__name__}")
    missing = sorted(_REQUIRED_KEYS - raw.keys())
    if missing:
        raise ValueError(f"usage record is missing keys: {', '.join(missing)}")
    unknown = sorted(str(key) for key in raw.keys() - _REQUIRED_KEYS - _OPTIONAL_KEYS)
    if unknown:
        raise ValueError(f"usage record has unknown keys: {', '.join(unknown)}")
    return UsageRecord(
        model=raw["model"],  # type: ignore[arg-type]
        input_tokens=raw["input_tokens"],  # type: ignore[arg-type]
        output_tokens=raw["output_tokens"],  # type: ignore[arg-type]
        cached_input_tokens=raw.get("cached_input_tokens", 0),  # type: ignore[arg-type]
    )


def aggregate_usage(
    records: Iterable[UsageRecord], prices: Mapping[str, TokenPrice]
) -> UsageReport:
    """Aggregate ``records`` per model, pricing those listed in ``prices``."""
    if not isinstance(prices, Mapping):
        raise TypeError(f"prices must be a mapping, got {type(prices).__name__}")
    for model, price in prices.items():
        _check_model(model)
        if not isinstance(price, TokenPrice):
            raise TypeError(f"price for {model!r} must be a TokenPrice, got {type(price).__name__}")

    totals: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        if not isinstance(record, UsageRecord):
            raise TypeError(
                f"record {index} must be a UsageRecord, got {type(record).__name__}"
            )
        counts = totals.setdefault(record.model, [0, 0, 0, 0])
        counts[0] += 1
        counts[1] += record.input_tokens
        counts[2] += record.cached_input_tokens
        counts[3] += record.output_tokens

    priced: list[ModelUsage] = []
    unknown: list[ModelUsage] = []
    for model in sorted(totals):
        count, input_tokens, cached_input_tokens, output_tokens = totals[model]
        price = prices.get(model)
        cost = (
            None
            if price is None
            else _cost_microdollars(input_tokens, cached_input_tokens, output_tokens, price)
        )
        usage = ModelUsage(
            model=model,
            records=count,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
            cost_microdollars=cost,
        )
        (unknown if cost is None else priced).append(usage)
    return UsageReport(priced=tuple(priced), unknown=tuple(unknown))
