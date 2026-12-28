"""Aggregate model token usage into exact integer microdollar totals.

Pure standard library.  :func:`aggregate_usage` takes usage records, either
:class:`UsageRecord` instances or mappings with:

- ``model``: the model name, required non-empty string;
- ``input_tokens``: prompt tokens including cached ones, required;
- ``output_tokens``: completion tokens, required;
- ``cached_input_tokens``: prompt tokens served from cache, optional
  (default ``0``, never more than ``input_tokens``).

Token counts must be non-negative integers (``bool`` is rejected) and no
other keys are accepted.  Prices are :class:`ModelPrice` values in integer
microdollars per million tokens.  Cost is accumulated exactly in
microdollar-per-million units and rounded half up to whole microdollars only
once per model and once for the grand total, so no float ever touches money.

Records whose model has no price are still counted for tokens and cache hits
but are isolated from cost: their :class:`ModelUsage` has
``cost_microdollars=None`` and their model is listed in
:attr:`TokenMeterReport.unknown_cost_models`.  Models are ordered by name so
the output is deterministic regardless of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ModelPrice",
    "ModelUsage",
    "TokenMeterReport",
    "UsageRecord",
    "aggregate_usage",
    "parse_usage_record",
]

TOKENS_PER_PRICE_UNIT = 1_000_000

_REQUIRED_KEYS = frozenset({"model", "input_tokens", "output_tokens"})
_ALLOWED_KEYS = _REQUIRED_KEYS | {"cached_input_tokens"}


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


def _ratio(cached: int, total: int) -> float | None:
    return cached / total if total else None


def _round_micro(scaled: int) -> int:
    return (scaled + TOKENS_PER_PRICE_UNIT // 2) // TOKENS_PER_PRICE_UNIT


@dataclass(frozen=True)
class ModelPrice:
    """Integer microdollar prices per million tokens for one model."""

    input_per_mtok: int
    output_per_mtok: int
    cached_input_per_mtok: int

    def __post_init__(self) -> None:
        _check_count("input_per_mtok", self.input_per_mtok)
        _check_count("output_per_mtok", self.output_per_mtok)
        _check_count("cached_input_per_mtok", self.cached_input_per_mtok)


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

    def scaled_cost(self, price: ModelPrice) -> int:
        """Exact cost in microdollars times :data:`TOKENS_PER_PRICE_UNIT`."""
        uncached = self.input_tokens - self.cached_input_tokens
        return (
            uncached * price.input_per_mtok
            + self.cached_input_tokens * price.cached_input_per_mtok
            + self.output_tokens * price.output_per_mtok
        )


@dataclass(frozen=True)
class ModelUsage:
    """Aggregated usage of one model; cost is ``None`` when it is unpriced."""

    model: str
    records: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_microdollars: int | None

    @property
    def cache_hit_ratio(self) -> float | None:
        """Share of input tokens served from cache, ``None`` without input."""
        return _ratio(self.cached_input_tokens, self.input_tokens)


@dataclass(frozen=True)
class TokenMeterReport:
    """Per-model usage ordered by model name plus grand totals."""

    models: tuple[ModelUsage, ...]
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_microdollars: int
    unknown_cost_models: tuple[str, ...]

    @property
    def cache_hit_ratio(self) -> float | None:
        """Share of all input tokens served from cache, ``None`` without input."""
        return _ratio(self.cached_input_tokens, self.input_tokens)


def parse_usage_record(raw: Mapping[str, object]) -> UsageRecord:
    """Validate a raw mapping and build a :class:`UsageRecord` from it."""
    if not isinstance(raw, Mapping):
        raise TypeError(f"usage record must be a mapping, got {type(raw).__name__}")
    missing = sorted(_REQUIRED_KEYS - raw.keys())
    if missing:
        raise ValueError(f"usage record is missing keys: {', '.join(missing)}")
    unknown = sorted(str(key) for key in raw.keys() - _ALLOWED_KEYS)
    if unknown:
        raise ValueError(f"usage record has unknown keys: {', '.join(unknown)}")
    return UsageRecord(
        model=raw["model"],  # type: ignore[arg-type]
        input_tokens=raw["input_tokens"],  # type: ignore[arg-type]
        output_tokens=raw["output_tokens"],  # type: ignore[arg-type]
        cached_input_tokens=raw.get("cached_input_tokens", 0),  # type: ignore[arg-type]
    )


def _check_prices(prices: Mapping[str, ModelPrice]) -> None:
    if not isinstance(prices, Mapping):
        raise TypeError(f"prices must be a mapping, got {type(prices).__name__}")
    for model, price in prices.items():
        _check_model(model)
        if not isinstance(price, ModelPrice):
            raise TypeError(
                f"price for {model!r} must be a ModelPrice, got {type(price).__name__}"
            )


def aggregate_usage(
    records: Iterable[UsageRecord | Mapping[str, object]],
    prices: Mapping[str, ModelPrice],
) -> TokenMeterReport:
    """Aggregate usage per model and price it against ``prices``.

    Raises ``TypeError`` or ``ValueError`` naming the offending record index
    when any record is malformed; nothing is aggregated in that case.
    """
    _check_prices(prices)
    parsed: list[UsageRecord] = []
    for index, raw in enumerate(records):
        try:
            record = raw if isinstance(raw, UsageRecord) else parse_usage_record(raw)
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"record {index}: {exc}") from exc
        parsed.append(record)

    by_model: dict[str, list[UsageRecord]] = {}
    for record in parsed:
        by_model.setdefault(record.model, []).append(record)

    models: list[ModelUsage] = []
    total_scaled = 0
    unknown: list[str] = []
    for model in sorted(by_model):
        group = by_model[model]
        price = prices.get(model)
        cost: int | None = None
        if price is None:
            unknown.append(model)
        else:
            scaled = sum(record.scaled_cost(price) for record in group)
            total_scaled += scaled
            cost = _round_micro(scaled)
        models.append(
            ModelUsage(
                model=model,
                records=len(group),
                input_tokens=sum(r.input_tokens for r in group),
                cached_input_tokens=sum(r.cached_input_tokens for r in group),
                output_tokens=sum(r.output_tokens for r in group),
                cost_microdollars=cost,
            )
        )

    return TokenMeterReport(
        models=tuple(models),
        input_tokens=sum(m.input_tokens for m in models),
        cached_input_tokens=sum(m.cached_input_tokens for m in models),
        output_tokens=sum(m.output_tokens for m in models),
        cost_microdollars=_round_micro(total_scaled),
        unknown_cost_models=tuple(unknown),
    )
