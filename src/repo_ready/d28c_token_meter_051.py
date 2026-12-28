"""Aggregate model token usage into exact integer microdollar totals.

Pure standard library (variant d28c-051).  Costs are never computed with
floats.  A price is an integer number of microdollars per one million tokens,
so the cost of a token count is ``tokens * price / 1_000_000`` microdollars.
Per model, the numerator is summed exactly and rounded once, half up, to whole
microdollars.

Cache hit ratios are :class:`fractions.Fraction` values:
``cached_input_tokens / input_tokens``, or ``None`` when no input tokens were
recorded.

Models without a price are isolated: their tokens are counted, but their cost
is ``None`` and they are excluded from the microdollar total.  They are listed
in :attr:`TokenSummary.unknown_cost_models`.

Output ordering is deterministic: model summaries and unknown-cost model names
are sorted by model name.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Union

__all__ = [
    "MICRODOLLARS_PER_DOLLAR",
    "TOKENS_PER_PRICE_UNIT",
    "ModelPrice",
    "ModelSummary",
    "TokenSummary",
    "UsageRecord",
    "parse_usage_record",
    "summarize_usage",
]

TOKENS_PER_PRICE_UNIT = 1_000_000
MICRODOLLARS_PER_DOLLAR = 1_000_000

_RECORD_KEYS = frozenset({"model", "input_tokens", "output_tokens", "cached_input_tokens"})


def _require_int(name: str, value: object, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_model(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"model must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("model must be a non-empty string")
    return value


@dataclass(frozen=True)
class UsageRecord:
    """Token usage of one model in one request or batch.

    ``cached_input_tokens`` is the part of ``input_tokens`` served from cache.
    """

    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0

    def __post_init__(self) -> None:
        _require_model(self.model)
        _require_int("input_tokens", self.input_tokens)
        _require_int("output_tokens", self.output_tokens)
        _require_int("cached_input_tokens", self.cached_input_tokens)
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError(
                "cached_input_tokens cannot exceed input_tokens "
                f"({self.cached_input_tokens} > {self.input_tokens})"
            )


@dataclass(frozen=True)
class ModelPrice:
    """Integer microdollars per one million tokens.

    ``cached_input_per_mtok`` is optional; when ``None``, cached input tokens
    are billed at ``input_per_mtok``.
    """

    input_per_mtok: int
    output_per_mtok: int
    cached_input_per_mtok: Union[int, None] = None

    def __post_init__(self) -> None:
        _require_int("input_per_mtok", self.input_per_mtok)
        _require_int("output_per_mtok", self.output_per_mtok)
        if self.cached_input_per_mtok is not None:
            _require_int("cached_input_per_mtok", self.cached_input_per_mtok)


@dataclass(frozen=True)
class ModelSummary:
    """Aggregated usage of one priced or unpriced model.

    ``cost_microdollars`` is ``None`` for an unknown-cost model.
    ``cache_hit_ratio`` is ``None`` when the model recorded no input tokens.
    """

    model: str
    records: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cache_hit_ratio: Union[Fraction, None]
    cost_microdollars: Union[int, None]


@dataclass(frozen=True)
class TokenSummary:
    """Totals across all models, with unknown-cost models isolated.

    ``total_microdollars`` sums priced models only.
    ``unknown_cost_models`` is sorted by name.
    """

    models: tuple[ModelSummary, ...] = field(default_factory=tuple)
    total_records: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cached_input_tokens: int = 0
    cache_hit_ratio: Union[Fraction, None] = None
    total_microdollars: int = 0
    unknown_cost_models: tuple[str, ...] = field(default_factory=tuple)
    unknown_cost_input_tokens: int = 0
    unknown_cost_output_tokens: int = 0


def parse_usage_record(data: object) -> UsageRecord:
    """Build a :class:`UsageRecord` from a mapping.

    Required keys: ``model``, ``input_tokens``, ``output_tokens``.
    Optional key: ``cached_input_tokens`` (default 0).  Unknown keys are
    rejected.
    """
    if not isinstance(data, Mapping):
        raise TypeError(f"usage record must be a mapping, got {type(data).__name__}")
    unknown = set(data.keys()) - _RECORD_KEYS
    if unknown:
        raise ValueError(f"unknown usage record keys: {sorted(map(str, unknown))}")
    for key in ("model", "input_tokens", "output_tokens"):
        if key not in data:
            raise ValueError(f"usage record is missing required key {key!r}")
    return UsageRecord(
        model=data["model"],
        input_tokens=data["input_tokens"],
        output_tokens=data["output_tokens"],
        cached_input_tokens=data.get("cached_input_tokens", 0),
    )


def _coerce_record(item: object) -> UsageRecord:
    if isinstance(item, UsageRecord):
        return item
    return parse_usage_record(item)


def _validate_prices(prices: object) -> dict[str, ModelPrice]:
    if not isinstance(prices, Mapping):
        raise TypeError(f"prices must be a mapping, got {type(prices).__name__}")
    checked: dict[str, ModelPrice] = {}
    for model, price in prices.items():
        _require_model(model)
        if not isinstance(price, ModelPrice):
            raise TypeError(f"price for {model!r} must be a ModelPrice, got {type(price).__name__}")
        checked[model] = price
    return checked


def _round_half_up(numerator: int) -> int:
    # numerator is in units of microdollars * TOKENS_PER_PRICE_UNIT, never negative.
    return (numerator + TOKENS_PER_PRICE_UNIT // 2) // TOKENS_PER_PRICE_UNIT


def _model_cost(price: ModelPrice, usage: "_Accumulator") -> int:
    cached_rate = (
        price.input_per_mtok
        if price.cached_input_per_mtok is None
        else price.cached_input_per_mtok
    )
    uncached = usage.input_tokens - usage.cached_input_tokens
    numerator = (
        uncached * price.input_per_mtok
        + usage.cached_input_tokens * cached_rate
        + usage.output_tokens * price.output_per_mtok
    )
    return _round_half_up(numerator)


@dataclass
class _Accumulator:
    records: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0


def summarize_usage(
    records: Iterable[Union[UsageRecord, Mapping[str, object]]],
    prices: Mapping[str, ModelPrice],
) -> TokenSummary:
    """Aggregate usage records against a price table.

    ``records`` is an iterable of :class:`UsageRecord` or mappings accepted by
    :func:`parse_usage_record`.  ``prices`` maps model names to
    :class:`ModelPrice`; a model missing from it is unknown-cost.  Both
    arguments are required, and ``None`` is rejected.  An empty ``records``
    yields an empty summary.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError(f"records must be an iterable of usage records, got {type(records).__name__}")
    price_table = _validate_prices(prices)

    buckets: dict[str, _Accumulator] = {}
    for item in records:
        rec = _coerce_record(item)
        acc = buckets.setdefault(rec.model, _Accumulator())
        acc.records += 1
        acc.input_tokens += rec.input_tokens
        acc.output_tokens += rec.output_tokens
        acc.cached_input_tokens += rec.cached_input_tokens

    summaries: list[ModelSummary] = []
    unknown: list[str] = []
    total = _Accumulator()
    total_microdollars = 0
    unknown_in = 0
    unknown_out = 0
    for model in sorted(buckets):
        acc = buckets[model]
        total.records += acc.records
        total.input_tokens += acc.input_tokens
        total.output_tokens += acc.output_tokens
        total.cached_input_tokens += acc.cached_input_tokens
        ratio = (
            Fraction(acc.cached_input_tokens, acc.input_tokens) if acc.input_tokens else None
        )
        price = price_table.get(model)
        if price is None:
            cost: Union[int, None] = None
            unknown.append(model)
            unknown_in += acc.input_tokens
            unknown_out += acc.output_tokens
        else:
            cost = _model_cost(price, acc)
            total_microdollars += cost
        summaries.append(
            ModelSummary(
                model=model,
                records=acc.records,
                input_tokens=acc.input_tokens,
                output_tokens=acc.output_tokens,
                cached_input_tokens=acc.cached_input_tokens,
                cache_hit_ratio=ratio,
                cost_microdollars=cost,
            )
        )

    return TokenSummary(
        models=tuple(summaries),
        total_records=total.records,
        total_input_tokens=total.input_tokens,
        total_output_tokens=total.output_tokens,
        total_cached_input_tokens=total.cached_input_tokens,
        cache_hit_ratio=(
            Fraction(total.cached_input_tokens, total.input_tokens) if total.input_tokens else None
        ),
        total_microdollars=total_microdollars,
        unknown_cost_models=tuple(unknown),
        unknown_cost_input_tokens=unknown_in,
        unknown_cost_output_tokens=unknown_out,
    )
