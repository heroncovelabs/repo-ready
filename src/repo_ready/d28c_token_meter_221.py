"""Aggregate model token usage into exact microdollar totals (variant d28c-221).

Inputs
------
:class:`UsageRecord` describes one model call: the model name, the number of
input tokens (of which ``cached_input_tokens`` were served from the prompt
cache) and the number of output tokens.  Records may also be given as plain
mappings with exactly those keys; :func:`parse_record` validates them.

:class:`ModelPrice` holds integer prices in microdollars per million tokens
for uncached input, cached input and output tokens.

Model
-----
Records are grouped per model.  For a priced model the cost is::

    numerator = (input - cached) * input_rate
                + cached * cached_input_rate
                + output * output_rate
    cost      = numerator / 1_000_000, rounded half-up to a whole microdollar

Rounding happens once per model, so totals are exact integers and do not
depend on record order.  Models without a price are isolated: their tokens
are still counted, but their cost is ``None`` and they are excluded from
``known_cost_microdollars`` and listed in ``unknown_cost_models``.

Cache-hit ratios are exact :class:`fractions.Fraction` values of
``cached / input`` and ``None`` when no input tokens were seen.  Output is
sorted by model name.  Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "MeterReport",
    "ModelPrice",
    "ModelUsage",
    "UsageRecord",
    "aggregate_usage",
    "parse_record",
]

_TOKENS_PER_PRICE_UNIT = 1_000_000
_RECORD_KEYS = frozenset({"model", "input_tokens", "output_tokens", "cached_input_tokens"})
_REQUIRED_RECORD_KEYS = frozenset({"model", "input_tokens", "output_tokens"})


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


def _cache_ratio(cached: int, total: int) -> Fraction | None:
    return Fraction(cached, total) if total else None


@dataclass(frozen=True)
class ModelPrice:
    """Integer microdollar prices per million tokens."""

    input_per_mtok: int
    cached_input_per_mtok: int
    output_per_mtok: int

    def __post_init__(self) -> None:
        _check_count("input_per_mtok", self.input_per_mtok)
        _check_count("cached_input_per_mtok", self.cached_input_per_mtok)
        _check_count("output_per_mtok", self.output_per_mtok)


@dataclass(frozen=True)
class UsageRecord:
    """Token counts for a single model call."""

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
    """Aggregated usage for one model; ``cost_microdollars`` is ``None`` if unpriced."""

    model: str
    records: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_microdollars: int | None

    @property
    def cache_hit_ratio(self) -> Fraction | None:
        return _cache_ratio(self.cached_input_tokens, self.input_tokens)


@dataclass(frozen=True)
class MeterReport:
    """Per-model usage sorted by model name, plus overall totals."""

    models: tuple[ModelUsage, ...]
    known_cost_microdollars: int
    unknown_cost_models: tuple[str, ...]

    @property
    def records(self) -> int:
        return sum(usage.records for usage in self.models)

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
    def cache_hit_ratio(self) -> Fraction | None:
        return _cache_ratio(self.cached_input_tokens, self.input_tokens)


def parse_record(raw: Mapping[str, object]) -> UsageRecord:
    """Build a :class:`UsageRecord` from a mapping, rejecting missing or unknown keys."""
    if not isinstance(raw, Mapping):
        raise TypeError(f"record must be a mapping, got {type(raw).__name__}")
    missing = sorted(_REQUIRED_RECORD_KEYS - raw.keys())
    if missing:
        raise ValueError(f"record is missing keys: {', '.join(missing)}")
    unknown = sorted(str(key) for key in raw.keys() - _RECORD_KEYS)
    if unknown:
        raise ValueError(f"record has unknown keys: {', '.join(unknown)}")
    return UsageRecord(
        model=raw["model"],  # type: ignore[arg-type]
        input_tokens=raw["input_tokens"],  # type: ignore[arg-type]
        output_tokens=raw["output_tokens"],  # type: ignore[arg-type]
        cached_input_tokens=raw.get("cached_input_tokens", 0),  # type: ignore[arg-type]
    )


def _price_microdollars(usage: UsageRecord, price: ModelPrice) -> int:
    numerator = (
        (usage.input_tokens - usage.cached_input_tokens) * price.input_per_mtok
        + usage.cached_input_tokens * price.cached_input_per_mtok
        + usage.output_tokens * price.output_per_mtok
    )
    return (2 * numerator + _TOKENS_PER_PRICE_UNIT) // (2 * _TOKENS_PER_PRICE_UNIT)


def aggregate_usage(
    records: Iterable[UsageRecord | Mapping[str, object]],
    prices: Mapping[str, ModelPrice],
) -> MeterReport:
    """Aggregate ``records`` per model and price them with ``prices``."""
    for name, price in prices.items():
        _check_model(name)
        if not isinstance(price, ModelPrice):
            raise TypeError(f"price for {name!r} must be a ModelPrice, got {type(price).__name__}")

    counts: dict[str, int] = {}
    totals: dict[str, UsageRecord] = {}
    for index, raw in enumerate(records):
        try:
            record = raw if isinstance(raw, UsageRecord) else parse_record(raw)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from None
        previous = totals.get(record.model)
        if previous is not None:
            record = UsageRecord(
                model=record.model,
                input_tokens=previous.input_tokens + record.input_tokens,
                output_tokens=previous.output_tokens + record.output_tokens,
                cached_input_tokens=previous.cached_input_tokens + record.cached_input_tokens,
            )
        totals[record.model] = record
        counts[record.model] = counts.get(record.model, 0) + 1

    models: list[ModelUsage] = []
    for name in sorted(totals):
        total = totals[name]
        price = prices.get(name)
        models.append(
            ModelUsage(
                model=name,
                records=counts[name],
                input_tokens=total.input_tokens,
                cached_input_tokens=total.cached_input_tokens,
                output_tokens=total.output_tokens,
                cost_microdollars=None if price is None else _price_microdollars(total, price),
            )
        )
    return MeterReport(
        models=tuple(models),
        known_cost_microdollars=sum(
            usage.cost_microdollars for usage in models if usage.cost_microdollars is not None
        ),
        unknown_cost_models=tuple(usage.model for usage in models if usage.cost_microdollars is None),
    )
