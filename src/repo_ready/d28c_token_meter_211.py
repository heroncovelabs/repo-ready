"""Aggregate model token usage into exact integer microdollar totals.

Pure standard library.  Costs are never computed with floating point: every
amount is an ``int`` count of microdollars (1 USD = 1_000_000 microdollars).

Inputs
------
- :class:`UsageRecord`: one usage event for one model.  ``input_tokens`` is the
  total prompt token count, of which ``cached_input_tokens`` were served from
  the prompt cache.  ``cost_microdollars`` is an optional cost already reported
  by the provider; when it is ``None`` the cost is derived from a
  :class:`ModelPrice` for the model, if one is supplied.
- :class:`ModelPrice`: per-model rates in microdollars per million tokens.

Cost rule
---------
A record's cost is the reported cost when present, otherwise
``(uncached_input * input_rate + cached_input * cached_rate
  + output * output_rate) / 1_000_000`` rounded half up to a whole microdollar.
If neither a reported cost nor a price exists the record's cost is *unknown*.
Unknown-cost records never contribute to any cost total; they are isolated
and counted separately, while their token counts still appear in token totals.

Outputs
-------
:func:`aggregate_usage` returns a :class:`UsageSummary` with per-model
:class:`ModelSummary` entries sorted by model name, plus overall totals.
Cache-hit ratios are ``cached_input_tokens / input_tokens`` (``None`` when no
input tokens were recorded).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "MICRODOLLARS_PER_USD",
    "ModelPrice",
    "ModelSummary",
    "UsageRecord",
    "UsageSummary",
    "aggregate_usage",
    "record_cost",
]

MICRODOLLARS_PER_USD = 1_000_000
_PER_MILLION = 1_000_000


def _check_model(value: object, field_name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field_name} must be a str, not {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _check_count(value: object, field_name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{field_name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{field_name} must be >= 0, got {value}")
    return value


def _check_optional_count(value: object, field_name: str) -> int | None:
    if value is None:
        return None
    return _check_count(value, field_name)


@dataclass(frozen=True)
class ModelPrice:
    """Rates in microdollars per million tokens for one model."""

    model: str
    input_per_mtok: int
    output_per_mtok: int
    cached_input_per_mtok: int | None = None

    def __post_init__(self) -> None:
        _check_model(self.model, "model")
        _check_count(self.input_per_mtok, "input_per_mtok")
        _check_count(self.output_per_mtok, "output_per_mtok")
        _check_optional_count(self.cached_input_per_mtok, "cached_input_per_mtok")


@dataclass(frozen=True)
class UsageRecord:
    """One token usage event for one model."""

    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    cost_microdollars: int | None = None

    def __post_init__(self) -> None:
        _check_model(self.model, "model")
        _check_count(self.input_tokens, "input_tokens")
        _check_count(self.output_tokens, "output_tokens")
        _check_count(self.cached_input_tokens, "cached_input_tokens")
        _check_optional_count(self.cost_microdollars, "cost_microdollars")
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError(
                "cached_input_tokens cannot exceed input_tokens "
                f"({self.cached_input_tokens} > {self.input_tokens})"
            )


@dataclass(frozen=True)
class ModelSummary:
    """Token and cost totals for one model."""

    model: str
    records: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cache_hit_ratio: float | None
    cost_microdollars: int
    unknown_cost_records: int


@dataclass(frozen=True)
class UsageSummary:
    """Overall totals plus the per-model breakdown (sorted by model name)."""

    models: tuple[ModelSummary, ...] = field(default_factory=tuple)
    records: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cache_hit_ratio: float | None = None
    cost_microdollars: int = 0
    unknown_cost_records: int = 0
    unknown_cost_models: tuple[str, ...] = field(default_factory=tuple)

    @property
    def cost_usd_text(self) -> str:
        """Known cost formatted exactly as ``$D.dddddd`` (no floats)."""
        dollars, micro = divmod(self.cost_microdollars, MICRODOLLARS_PER_USD)
        return f"${dollars}.{micro:06d}"


def _check_record(record: object, index: int) -> UsageRecord:
    if not isinstance(record, UsageRecord):
        raise TypeError(
            f"records[{index}] must be a UsageRecord, not {type(record).__name__}"
        )
    return record


def _check_prices(prices: object) -> dict[str, ModelPrice]:
    if prices is None:
        return {}
    if not isinstance(prices, Mapping):
        raise TypeError(
            f"prices must be a mapping of model to ModelPrice, not {type(prices).__name__}"
        )
    table: dict[str, ModelPrice] = {}
    for key, price in prices.items():
        if type(key) is not str:
            raise TypeError(f"price keys must be str, not {type(key).__name__}")
        if not isinstance(price, ModelPrice):
            raise TypeError(
                f"prices[{key!r}] must be a ModelPrice, not {type(price).__name__}"
            )
        if price.model != key:
            raise ValueError(f"price key {key!r} does not match model {price.model!r}")
        table[key] = price
    return table


def record_cost(
    record: UsageRecord, price: ModelPrice | None = None
) -> int | None:
    """Return the record's cost in microdollars, or ``None`` when unknown."""
    if not isinstance(record, UsageRecord):
        raise TypeError(f"record must be a UsageRecord, not {type(record).__name__}")
    if record.cost_microdollars is not None:
        return record.cost_microdollars
    if price is None:
        return None
    if not isinstance(price, ModelPrice):
        raise TypeError(f"price must be a ModelPrice, not {type(price).__name__}")
    if price.model != record.model:
        raise ValueError(
            f"price model {price.model!r} does not match record model {record.model!r}"
        )
    cached_rate = price.cached_input_per_mtok
    if cached_rate is None:
        cached_rate = price.input_per_mtok
    uncached = record.input_tokens - record.cached_input_tokens
    numerator = (
        uncached * price.input_per_mtok
        + record.cached_input_tokens * cached_rate
        + record.output_tokens * price.output_per_mtok
    )
    # Round half up to a whole microdollar, using integer arithmetic only.
    return (numerator + _PER_MILLION // 2) // _PER_MILLION


def _ratio(cached: int, input_tokens: int) -> float | None:
    if input_tokens == 0:
        return None
    return cached / input_tokens


def aggregate_usage(
    records: Iterable[UsageRecord],
    prices: Mapping[str, ModelPrice] | None = None,
) -> UsageSummary:
    """Aggregate usage records into exact microdollar totals per model.

    ``records`` may be empty.  ``prices`` maps model name to :class:`ModelPrice`
    and is used only for records without a reported cost.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError("records must be an iterable of UsageRecord")
    price_table = _check_prices(prices)
    checked = [_check_record(r, i) for i, r in enumerate(records)]

    grouped: dict[str, list[UsageRecord]] = {}
    for record in checked:
        grouped.setdefault(record.model, []).append(record)

    summaries: list[ModelSummary] = []
    for model in sorted(grouped):
        items = grouped[model]
        cost = 0
        unknown = 0
        for record in items:
            value = record_cost(record, price_table.get(model))
            if value is None:
                unknown += 1
            else:
                cost += value
        inputs = sum(r.input_tokens for r in items)
        cached = sum(r.cached_input_tokens for r in items)
        summaries.append(
            ModelSummary(
                model=model,
                records=len(items),
                input_tokens=inputs,
                output_tokens=sum(r.output_tokens for r in items),
                cached_input_tokens=cached,
                cache_hit_ratio=_ratio(cached, inputs),
                cost_microdollars=cost,
                unknown_cost_records=unknown,
            )
        )

    total_inputs = sum(s.input_tokens for s in summaries)
    total_cached = sum(s.cached_input_tokens for s in summaries)
    return UsageSummary(
        models=tuple(summaries),
        records=len(checked),
        input_tokens=total_inputs,
        output_tokens=sum(s.output_tokens for s in summaries),
        cached_input_tokens=total_cached,
        cache_hit_ratio=_ratio(total_cached, total_inputs),
        cost_microdollars=sum(s.cost_microdollars for s in summaries),
        unknown_cost_records=sum(s.unknown_cost_records for s in summaries),
        unknown_cost_models=tuple(s.model for s in summaries if s.unknown_cost_records),
    )
