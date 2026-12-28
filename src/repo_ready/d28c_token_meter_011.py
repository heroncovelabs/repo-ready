"""Aggregate model token usage into exact integer microdollar costs.

Pure standard library.  :func:`aggregate_token_usage` takes usage records and a
price table and returns a :class:`TokenMeterReport`.

Each usage record is a mapping with:

- ``model``: non-empty model name, required;
- ``input_tokens``: non-negative int, required; includes cached tokens;
- ``output_tokens``: non-negative int, required;
- ``cached_input_tokens``: non-negative int, optional (default 0); must not
  exceed ``input_tokens``.

Prices are :class:`ModelPrice` values, given in microdollars per one million
tokens, so every price is an exact integer.  A model's cost is computed in
exact integer arithmetic over all of its records, then rounded once, half up,
to whole microdollars.  Cached input tokens are billed at the cached price and
the remaining input tokens at the input price.

Models without a price are not guessed at: they are reported with
``cost_microdollars=None``, listed in ``unpriced_models`` and excluded from
``total_microdollars``.

Models are reported sorted by name, so the output is deterministic.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "ModelPrice",
    "ModelUsage",
    "TokenMeterReport",
    "aggregate_token_usage",
]

TOKENS_PER_UNIT = 1_000_000
_USAGE_KEYS = frozenset(
    {"model", "input_tokens", "output_tokens", "cached_input_tokens"}
)


def _check_int(value: object, name: str) -> int:
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _check_model(value: object, name: str = "model") -> str:
    if type(value) is not str:
        raise TypeError(f"{name} must be a str, not {type(value).__name__}")
    if not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class ModelPrice:
    """Prices for one model, in microdollars per million tokens."""

    input_per_mtok: int
    output_per_mtok: int
    cached_input_per_mtok: int | None = None

    def __post_init__(self) -> None:
        _check_int(self.input_per_mtok, "input_per_mtok")
        _check_int(self.output_per_mtok, "output_per_mtok")
        if self.cached_input_per_mtok is not None:
            _check_int(self.cached_input_per_mtok, "cached_input_per_mtok")

    @property
    def effective_cached_per_mtok(self) -> int:
        """Price of a cached input token; defaults to the input price."""
        if self.cached_input_per_mtok is None:
            return self.input_per_mtok
        return self.cached_input_per_mtok


@dataclass(frozen=True)
class ModelUsage:
    """Aggregated usage of one model.

    ``cost_microdollars`` is ``None`` when the model has no price.
    ``cache_hit_ratio`` is ``cached_input_tokens / input_tokens`` or ``None``
    when no input tokens were used.
    """

    model: str
    records: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cost_microdollars: int | None
    cache_hit_ratio: float | None

    @property
    def priced(self) -> bool:
        return self.cost_microdollars is not None


@dataclass(frozen=True)
class TokenMeterReport:
    """Totals over all models, sorted by model name."""

    models: tuple[ModelUsage, ...] = field(default=())
    total_microdollars: int = 0
    unpriced_models: tuple[str, ...] = field(default=())
    cache_hit_ratio: float | None = None


def _parse_record(record: object, index: int) -> tuple[str, int, int, int]:
    if not isinstance(record, Mapping):
        raise TypeError(
            f"record {index} must be a mapping, not {type(record).__name__}"
        )
    keys = set(record.keys())
    unknown = keys - _USAGE_KEYS
    if unknown:
        raise ValueError(f"record {index} has unknown keys: {sorted(map(str, unknown))}")
    for required in ("model", "input_tokens", "output_tokens"):
        if required not in record:
            raise ValueError(f"record {index} is missing '{required}'")
    try:
        model = _check_model(record["model"])
        input_tokens = _check_int(record["input_tokens"], "input_tokens")
        output_tokens = _check_int(record["output_tokens"], "output_tokens")
        cached = record.get("cached_input_tokens", 0)
        cached = _check_int(cached, "cached_input_tokens")
    except (TypeError, ValueError) as exc:
        raise type(exc)(f"record {index}: {exc}") from None
    if cached > input_tokens:
        raise ValueError(
            f"record {index}: cached_input_tokens ({cached}) exceeds "
            f"input_tokens ({input_tokens})"
        )
    return model, input_tokens, output_tokens, cached


def _round_microdollars(numerator: int) -> int:
    """Divide a non-negative integer by 1e6, rounding half up."""
    return (numerator + TOKENS_PER_UNIT // 2) // TOKENS_PER_UNIT


def _validate_prices(prices: object) -> dict[str, ModelPrice]:
    if not isinstance(prices, Mapping):
        raise TypeError(f"prices must be a mapping, not {type(prices).__name__}")
    checked: dict[str, ModelPrice] = {}
    for key, price in prices.items():
        name = _check_model(key, "price model name")
        if not isinstance(price, ModelPrice):
            raise TypeError(
                f"price for {name!r} must be a ModelPrice, "
                f"not {type(price).__name__}"
            )
        checked[name] = price
    return checked


def aggregate_token_usage(
    records: Iterable[Mapping[str, object]],
    prices: Mapping[str, ModelPrice],
) -> TokenMeterReport:
    """Aggregate usage records into a :class:`TokenMeterReport`.

    Raises ``TypeError`` for wrongly typed arguments or record fields and
    ``ValueError`` for invalid values, such as negative counts, empty model
    names, unknown keys, or cached tokens above the input total.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError(
            f"records must be an iterable of mappings, not {type(records).__name__}"
        )
    price_table = _validate_prices(prices)

    counts: dict[str, int] = {}
    totals: dict[str, list[int]] = {}  # input, output, cached, numerator
    for index, record in enumerate(records):
        model, input_tokens, output_tokens, cached = _parse_record(record, index)
        counts[model] = counts.get(model, 0) + 1
        acc = totals.setdefault(model, [0, 0, 0, 0])
        acc[0] += input_tokens
        acc[1] += output_tokens
        acc[2] += cached
        price = price_table.get(model)
        if price is not None:
            acc[3] += (
                (input_tokens - cached) * price.input_per_mtok
                + cached * price.effective_cached_per_mtok
                + output_tokens * price.output_per_mtok
            )

    models: list[ModelUsage] = []
    total = 0
    unpriced: list[str] = []
    all_input = 0
    all_cached = 0
    for model in sorted(totals):
        input_tokens, output_tokens, cached, numerator = totals[model]
        priced = model in price_table
        cost = _round_microdollars(numerator) if priced else None
        if priced:
            total += cost  # type: ignore[operator]
        else:
            unpriced.append(model)
        all_input += input_tokens
        all_cached += cached
        models.append(
            ModelUsage(
                model=model,
                records=counts[model],
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cached_input_tokens=cached,
                cost_microdollars=cost,
                cache_hit_ratio=_ratio(cached, input_tokens),
            )
        )
    return TokenMeterReport(
        models=tuple(models),
        total_microdollars=total,
        unpriced_models=tuple(unpriced),
        cache_hit_ratio=_ratio(all_cached, all_input),
    )


def _ratio(cached: int, input_tokens: int) -> float | None:
    if input_tokens == 0:
        return None
    return cached / input_tokens
