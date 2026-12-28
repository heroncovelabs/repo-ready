"""Aggregate model token usage records into exact cost and cache totals.

Pure standard library (variant d28c-231).  :func:`meter_token_usage` takes
usage records as mappings with:

- ``model``: the model identifier, a non-empty string, required;
- ``input_tokens``: prompt tokens including cached ones, required;
- ``output_tokens``: completion tokens, required;
- ``cached_input_tokens``: the part of ``input_tokens`` served from the
  prompt cache, optional and ``0`` by default.

Token counts must be non-negative integers (booleans are rejected) and
``cached_input_tokens`` may not exceed ``input_tokens``.

Prices are :class:`ModelPrice` entries in integer microdollars per million
tokens.  Each model's cost is computed from its exact integer token totals
and rounded half up to whole microdollars once, so totals never drift with
floating point.  Records for models missing from the price table are still
counted but get ``cost_microdollars=None`` and are listed in
:attr:`TokenMeterReport.unknown_cost_models`; they never contribute to
:attr:`TokenMeterReport.total_cost_microdollars`.

Per-model results are ordered by model name, so the output is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "TOKENS_PER_PRICE_UNIT",
    "ModelPrice",
    "ModelUsage",
    "TokenMeterReport",
    "meter_token_usage",
]

#: Prices are quoted per this many tokens.
TOKENS_PER_PRICE_UNIT = 1_000_000

_REQUIRED_FIELDS = ("input_tokens", "output_tokens")


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _ratio(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


@dataclass(frozen=True)
class ModelPrice:
    """Integer microdollars per million input, cached input and output tokens."""

    input_per_mtok: int
    cached_input_per_mtok: int
    output_per_mtok: int

    def __post_init__(self) -> None:
        for field in ("input_per_mtok", "cached_input_per_mtok", "output_per_mtok"):
            if not _is_count(getattr(self, field)):
                raise ValueError(f"{field} must be a non-negative integer")

    def cost_microdollars(self, input_tokens: int, cached_input_tokens: int, output_tokens: int) -> int:
        """Return the cost of the given token totals, rounded half up."""
        scaled = (
            (input_tokens - cached_input_tokens) * self.input_per_mtok
            + cached_input_tokens * self.cached_input_per_mtok
            + output_tokens * self.output_per_mtok
        )
        return (scaled + TOKENS_PER_PRICE_UNIT // 2) // TOKENS_PER_PRICE_UNIT


@dataclass(frozen=True)
class ModelUsage:
    """Usage totals for one model; ``cost_microdollars`` is ``None`` if unpriced."""

    model: str
    record_count: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_microdollars: int | None

    @property
    def cache_hit_ratio(self) -> float:
        """Share of input tokens served from cache, ``0.0`` without input."""
        return _ratio(self.cached_input_tokens, self.input_tokens)


@dataclass(frozen=True)
class TokenMeterReport:
    """Aggregated usage across all models, ordered by model name."""

    models: tuple[ModelUsage, ...]
    total_cost_microdollars: int
    unknown_cost_models: tuple[str, ...]

    @property
    def record_count(self) -> int:
        return sum(m.record_count for m in self.models)

    @property
    def input_tokens(self) -> int:
        return sum(m.input_tokens for m in self.models)

    @property
    def cached_input_tokens(self) -> int:
        return sum(m.cached_input_tokens for m in self.models)

    @property
    def output_tokens(self) -> int:
        return sum(m.output_tokens for m in self.models)

    @property
    def cache_hit_ratio(self) -> float:
        """Share of all input tokens served from cache, ``0.0`` without input."""
        return _ratio(self.cached_input_tokens, self.input_tokens)


def _parse_record(index: int, record: object) -> tuple[str, int, int, int]:
    if not isinstance(record, Mapping):
        raise ValueError(f"record {index} must be a mapping")
    model = record.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"record {index}: model must be a non-empty string")
    for field in _REQUIRED_FIELDS:
        if field not in record:
            raise ValueError(f"record {index}: missing {field}")
    input_tokens = record["input_tokens"]
    output_tokens = record["output_tokens"]
    cached_input_tokens = record.get("cached_input_tokens", 0)
    for field, value in (
        ("input_tokens", input_tokens),
        ("output_tokens", output_tokens),
        ("cached_input_tokens", cached_input_tokens),
    ):
        if not _is_count(value):
            raise ValueError(f"record {index}: {field} must be a non-negative integer")
    if cached_input_tokens > input_tokens:
        raise ValueError(f"record {index}: cached_input_tokens exceeds input_tokens")
    return model.strip(), input_tokens, cached_input_tokens, output_tokens


def meter_token_usage(
    records: Iterable[Mapping[str, object]],
    *,
    prices: Mapping[str, ModelPrice],
) -> TokenMeterReport:
    """Aggregate ``records`` per model and price them with ``prices``.

    Raises :class:`ValueError` for malformed records or price entries.
    """
    if not isinstance(prices, Mapping):
        raise ValueError("prices must be a mapping of model name to ModelPrice")
    for model, price in prices.items():
        if not isinstance(model, str) or not model.strip():
            raise ValueError("price table keys must be non-empty strings")
        if not isinstance(price, ModelPrice):
            raise ValueError(f"price for {model!r} must be a ModelPrice")

    totals: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        model, input_tokens, cached_input_tokens, output_tokens = _parse_record(index, record)
        entry = totals.setdefault(model, [0, 0, 0, 0])
        entry[0] += 1
        entry[1] += input_tokens
        entry[2] += cached_input_tokens
        entry[3] += output_tokens

    models = []
    for model in sorted(totals):
        count, input_tokens, cached_input_tokens, output_tokens = totals[model]
        price = prices.get(model)
        cost = None if price is None else price.cost_microdollars(input_tokens, cached_input_tokens, output_tokens)
        models.append(ModelUsage(model, count, input_tokens, cached_input_tokens, output_tokens, cost))

    return TokenMeterReport(
        models=tuple(models),
        total_cost_microdollars=sum(m.cost_microdollars for m in models if m.cost_microdollars is not None),
        unknown_cost_models=tuple(m.model for m in models if m.cost_microdollars is None),
    )
