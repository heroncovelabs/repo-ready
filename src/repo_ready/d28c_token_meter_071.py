"""Aggregate model token usage into exact microdollar totals.

Inputs
------
:class:`UsageRecord` describes one model call: the model name, the number of
input and output tokens, how many of the input tokens were served from cache,
and the cost in integer microdollars (``None`` when the cost is unknown).

Model
-----
:func:`aggregate_usage` groups records by model and produces, for every model
and for the whole batch:

* token totals (input, output, cached input) and the request count;
* ``cache_hit_ratio = cached_input_tokens / input_tokens`` (``None`` when there
  are no input tokens);
* ``known_cost_microdollars``: the exact integer sum of the costs that are
  known;
* ``unknown_cost_requests``: how many records had no cost.  Records with an
  unknown cost still count toward tokens and requests, but they never add to
  the cost total, so an unknown cost cannot silently change a known total.
  ``cost_complete`` is true only when no record had an unknown cost.

Output ordering is deterministic: per-model entries are sorted by model name
and record order does not affect any result.

Validation
----------
Every argument is checked before use.  Booleans are rejected where integers
are expected, and floats are rejected everywhere, so all arithmetic is exact.
Wrong types raise :class:`TypeError`; wrong values (empty model names,
negative counts, cached tokens above input tokens) raise :class:`ValueError`.
Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Optional

__all__ = [
    "UsageRecord",
    "ModelUsage",
    "UsageSummary",
    "aggregate_usage",
]


def _check_int(name: str, value: object, *, allow_none: bool = False) -> Optional[int]:
    if value is None:
        if allow_none:
            return None
        raise TypeError(f"{name} must be an int, not None")
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be >= 0, got {value}")
    return value


def _check_model(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"model must be a str, got {type(value).__name__}")
    if not value.strip():
        raise ValueError("model must be a non-empty string")
    return value


@dataclass(frozen=True)
class UsageRecord:
    """One model call.

    ``cost_microdollars`` is ``None`` when the cost of the call is unknown.
    """

    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    cost_microdollars: Optional[int] = None

    def __post_init__(self) -> None:
        _check_model(self.model)
        _check_int("input_tokens", self.input_tokens)
        _check_int("output_tokens", self.output_tokens)
        _check_int("cached_input_tokens", self.cached_input_tokens)
        _check_int("cost_microdollars", self.cost_microdollars, allow_none=True)
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError(
                "cached_input_tokens must not exceed input_tokens "
                f"({self.cached_input_tokens} > {self.input_tokens})"
            )


@dataclass(frozen=True)
class ModelUsage:
    """Aggregated usage for one model, or for the whole batch when ``model`` is ``None``."""

    model: Optional[str]
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    known_cost_microdollars: int = 0
    unknown_cost_requests: int = 0

    @property
    def cost_complete(self) -> bool:
        return self.unknown_cost_requests == 0

    @property
    def cache_hit_ratio(self) -> Optional[float]:
        if self.input_tokens == 0:
            return None
        return self.cached_input_tokens / self.input_tokens


@dataclass(frozen=True)
class UsageSummary:
    """Totals across all records plus a per-model breakdown sorted by model name."""

    total: ModelUsage
    models: tuple[ModelUsage, ...] = field(default_factory=tuple)


def _validate_record(record: object, index: int) -> UsageRecord:
    if not isinstance(record, UsageRecord):
        raise TypeError(
            f"records[{index}] must be a UsageRecord, got {type(record).__name__}"
        )
    return record


def _add(base: ModelUsage, record: UsageRecord, model: Optional[str]) -> ModelUsage:
    cost = record.cost_microdollars
    return ModelUsage(
        model=model,
        requests=base.requests + 1,
        input_tokens=base.input_tokens + record.input_tokens,
        output_tokens=base.output_tokens + record.output_tokens,
        cached_input_tokens=base.cached_input_tokens + record.cached_input_tokens,
        known_cost_microdollars=(
            base.known_cost_microdollars if cost is None else base.known_cost_microdollars + cost
        ),
        unknown_cost_requests=base.unknown_cost_requests + (1 if cost is None else 0),
    )


def aggregate_usage(records: Iterable[UsageRecord]) -> UsageSummary:
    """Aggregate usage records into totals and a per-model breakdown.

    ``records`` must be an iterable of :class:`UsageRecord`; an empty iterable
    yields zero totals and no model entries.
    """
    if records is None:
        raise TypeError("records must be an iterable, not None")
    if isinstance(records, (str, bytes, Mapping)):
        raise TypeError("records must be an iterable of UsageRecord, not a string or mapping")
    try:
        iterator = iter(records)
    except TypeError as exc:
        raise TypeError("records must be an iterable of UsageRecord") from exc

    total = ModelUsage(model=None)
    per_model: dict[str, ModelUsage] = {}
    for index, item in enumerate(iterator):
        record = _validate_record(item, index)
        total = _add(total, record, None)
        per_model[record.model] = _add(
            per_model.get(record.model, ModelUsage(model=record.model)),
            record,
            record.model,
        )

    models = tuple(per_model[name] for name in sorted(per_model))
    return UsageSummary(total=total, models=models)

