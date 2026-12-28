"""Aggregate model token usage records into exact microdollar cost totals.

Inputs
------
:class:`UsageRecord` describes one model call: the model name, the number of
input tokens (of which ``cached_input_tokens`` were served from the prompt
cache) and the number of output tokens.  Records may also be given as plain
mappings with exactly those keys; :func:`parse_record` validates them.

:class:`ModelPricing` gives integer microdollar prices per million tokens for
uncached input, cached input and output tokens.  ``pricing`` maps model names
to their prices.

Model
-----
For each model the token counts are summed and the cost is computed once::

    uncached_input = input_tokens - cached_input_tokens
    numerator      = uncached_input * input_price
                     + cached_input_tokens * cached_input_price
                     + output_tokens * output_price
    cost_micros    = numerator / 1_000_000, rounded half-up

The report total is the sum of the per-model costs, so it always agrees with
the per-model breakdown.  Cache-hit ratios are exact :class:`fractions.Fraction`
values of ``cached_input_tokens / input_tokens`` and ``None`` when no input
tokens were recorded.

Records for models missing from ``pricing`` are isolated: their tokens are
reported per model with ``cost_micros=None`` and their names are listed in
``unknown_models``, but they never contribute to ``total_cost_micros``.

Output ordering is deterministic: models are sorted by name regardless of
input order.  Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction

__all__ = [
    "ModelPricing",
    "ModelUsage",
    "UsageRecord",
    "UsageReport",
    "aggregate_usage",
    "parse_record",
]

TOKENS_PER_PRICE_UNIT = 1_000_000
_RECORD_KEYS = frozenset({"model", "input_tokens", "output_tokens", "cached_input_tokens"})
_REQUIRED_KEYS = frozenset({"model", "input_tokens", "output_tokens"})


def _check_count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _check_model(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"model must be a str, got {type(value).__name__}")
    if not value or value != value.strip():
        raise ValueError(f"model must be non-empty without surrounding whitespace, got {value!r}")
    return value


def _ratio(cached: int, total: int) -> Fraction | None:
    return Fraction(cached, total) if total else None


@dataclass(frozen=True)
class ModelPricing:
    """Integer microdollar prices per million tokens for one model."""

    input_micros_per_mtok: int
    cached_input_micros_per_mtok: int
    output_micros_per_mtok: int

    def __post_init__(self) -> None:
        _check_count("input_micros_per_mtok", self.input_micros_per_mtok)
        _check_count("cached_input_micros_per_mtok", self.cached_input_micros_per_mtok)
        _check_count("output_micros_per_mtok", self.output_micros_per_mtok)

    def cost_micros(self, input_tokens: int, cached_input_tokens: int, output_tokens: int) -> int:
        """Return the cost of the given token counts, rounded half-up to a microdollar."""
        numerator = (
            (input_tokens - cached_input_tokens) * self.input_micros_per_mtok
            + cached_input_tokens * self.cached_input_micros_per_mtok
            + output_tokens * self.output_micros_per_mtok
        )
        return (2 * numerator + TOKENS_PER_PRICE_UNIT) // (2 * TOKENS_PER_PRICE_UNIT)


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
                f"cached_input_tokens ({self.cached_input_tokens}) "
                f"exceeds input_tokens ({self.input_tokens})"
            )


@dataclass(frozen=True)
class ModelUsage:
    """Summed usage of one model; ``cost_micros`` is ``None`` for unpriced models."""

    model: str
    record_count: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_micros: int | None

    @property
    def cache_hit_ratio(self) -> Fraction | None:
        return _ratio(self.cached_input_tokens, self.input_tokens)


@dataclass(frozen=True)
class UsageReport:
    """Aggregated usage across all models, sorted by model name."""

    models: tuple[ModelUsage, ...]
    total_cost_micros: int
    unknown_models: tuple[str, ...]

    @property
    def record_count(self) -> int:
        return sum(usage.record_count for usage in self.models)

    @property
    def unknown_record_count(self) -> int:
        return sum(usage.record_count for usage in self.models if usage.cost_micros is None)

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
        return _ratio(self.cached_input_tokens, self.input_tokens)


def parse_record(data: Mapping[str, object]) -> UsageRecord:
    """Build a :class:`UsageRecord` from a mapping, rejecting missing or unknown keys."""
    if not isinstance(data, Mapping):
        raise TypeError(f"record must be a mapping, got {type(data).__name__}")
    keys = set(data)
    missing = _REQUIRED_KEYS - keys
    if missing:
        raise ValueError(f"record is missing keys: {', '.join(sorted(missing))}")
    unknown = keys - _RECORD_KEYS
    if unknown:
        raise ValueError(f"record has unknown keys: {', '.join(sorted(map(str, unknown)))}")
    return UsageRecord(
        model=data["model"],  # type: ignore[arg-type]
        input_tokens=data["input_tokens"],  # type: ignore[arg-type]
        output_tokens=data["output_tokens"],  # type: ignore[arg-type]
        cached_input_tokens=data.get("cached_input_tokens", 0),  # type: ignore[arg-type]
    )


def aggregate_usage(
    records: Iterable[UsageRecord | Mapping[str, object]],
    pricing: Mapping[str, ModelPricing],
) -> UsageReport:
    """Aggregate ``records`` per model and price them with ``pricing``."""
    if not isinstance(pricing, Mapping):
        raise TypeError(f"pricing must be a mapping, got {type(pricing).__name__}")
    for model, price in pricing.items():
        _check_model(model)
        if not isinstance(price, ModelPricing):
            raise TypeError(f"pricing[{model!r}] must be a ModelPricing, got {type(price).__name__}")

    # model -> [record_count, input_tokens, cached_input_tokens, output_tokens]
    totals: dict[str, list[int]] = {}
    for index, item in enumerate(records):
        try:
            record = item if isinstance(item, UsageRecord) else parse_record(item)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc
        bucket = totals.setdefault(record.model, [0, 0, 0, 0])
        bucket[0] += 1
        bucket[1] += record.input_tokens
        bucket[2] += record.cached_input_tokens
        bucket[3] += record.output_tokens

    models = []
    for model in sorted(totals):
        count, input_tokens, cached_tokens, output_tokens = totals[model]
        price = pricing.get(model)
        cost = None if price is None else price.cost_micros(input_tokens, cached_tokens, output_tokens)
        models.append(
            ModelUsage(model, count, input_tokens, cached_tokens, output_tokens, cost)
        )

    return UsageReport(
        models=tuple(models),
        total_cost_micros=sum(usage.cost_micros or 0 for usage in models),
        unknown_models=tuple(usage.model for usage in models if usage.cost_micros is None),
    )
