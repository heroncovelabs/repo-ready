"""Aggregate model token usage records into exact microdollar totals.

Pure standard library (variant d28c-191).  Each usage record is a mapping with:

- ``model``: non-empty model name, required;
- ``input_tokens``: non-negative integer, required;
- ``output_tokens``: non-negative integer, required;
- ``cached_tokens``: non-negative integer, optional (default ``0``), at most
  ``input_tokens``; the part of the input served from cache;
- ``cost_microdollars``: non-negative integer, or ``None`` when the cost is
  unknown, optional (default ``None``).

Costs are integers in millionths of a dollar, so totals are exact.  Records
with an unknown cost still count toward token totals, but they are isolated:
they never add to the known cost and are counted separately.

:func:`aggregate_usage` returns a :class:`UsageReport` with one
:class:`ModelTotals` per model, sorted by model name, plus overall totals.
Wrong types raise :class:`TypeError`; wrong values raise :class:`ValueError`.
Only ``None`` means "not given" for an optional field.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "ModelTotals",
    "TokenUsage",
    "UsageReport",
    "aggregate_usage",
    "parse_usage_record",
]

_RECORD_KEYS = frozenset(
    {"model", "input_tokens", "output_tokens", "cached_tokens", "cost_microdollars"}
)
_REQUIRED_KEYS = frozenset({"model", "input_tokens", "output_tokens"})


def _check_int(name: str, value: object, *, optional: bool = False) -> int | None:
    if value is None and optional:
        return None
    if type(value) is not int:  # rejects bool, float, str and subclasses
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


@dataclass(frozen=True)
class TokenUsage:
    """One validated usage record.  ``cost_microdollars`` is ``None`` if unknown."""

    model: str
    input_tokens: int
    output_tokens: int
    cached_tokens: int = 0
    cost_microdollars: int | None = None

    def __post_init__(self) -> None:
        if type(self.model) is not str:
            raise TypeError(f"model must be a str, got {type(self.model).__name__}")
        if not self.model.strip():
            raise ValueError("model must be a non-empty string")
        _check_int("input_tokens", self.input_tokens)
        _check_int("output_tokens", self.output_tokens)
        _check_int("cached_tokens", self.cached_tokens)
        _check_int("cost_microdollars", self.cost_microdollars, optional=True)
        if self.cached_tokens > self.input_tokens:
            raise ValueError(
                f"cached_tokens ({self.cached_tokens}) exceeds "
                f"input_tokens ({self.input_tokens})"
            )

    @property
    def cost_known(self) -> bool:
        return self.cost_microdollars is not None


def parse_usage_record(record: object) -> TokenUsage:
    """Validate a mapping into a :class:`TokenUsage`.

    Unknown keys, missing required keys and wrong types are rejected.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"usage record must be a Mapping, got {type(record).__name__}")
    keys = set(record.keys())
    if not all(type(k) is str for k in keys):
        raise TypeError("usage record keys must be strings")
    unknown = keys - _RECORD_KEYS
    if unknown:
        raise ValueError(f"unknown usage record keys: {sorted(unknown)}")
    missing = _REQUIRED_KEYS - keys
    if missing:
        raise ValueError(f"usage record is missing keys: {sorted(missing)}")
    return TokenUsage(
        model=record["model"],
        input_tokens=record["input_tokens"],
        output_tokens=record["output_tokens"],
        cached_tokens=record.get("cached_tokens", 0),
        cost_microdollars=record.get("cost_microdollars"),
    )


def _ratio(cached: int, inputs: int) -> float | None:
    if inputs == 0:
        return None
    return cached / inputs


@dataclass(frozen=True)
class ModelTotals:
    """Aggregated usage for one model.

    ``cache_hit_ratio`` is ``cached_tokens / input_tokens`` or ``None`` when
    there were no input tokens.  ``known_cost_microdollars`` sums only records
    whose cost is known; ``unknown_cost_records`` counts the rest.
    """

    model: str
    records: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    known_cost_microdollars: int = 0
    unknown_cost_records: int = 0

    @property
    def cache_hit_ratio(self) -> float | None:
        return _ratio(self.cached_tokens, self.input_tokens)


@dataclass(frozen=True)
class UsageReport:
    """Per-model totals (sorted by model name) and overall totals."""

    models: tuple[ModelTotals, ...] = field(default_factory=tuple)
    total: ModelTotals = ModelTotals(model="*")

    @property
    def cache_hit_ratio(self) -> float | None:
        return self.total.cache_hit_ratio


def _add(acc: ModelTotals, usage: TokenUsage) -> ModelTotals:
    known = usage.cost_microdollars
    return ModelTotals(
        model=acc.model,
        records=acc.records + 1,
        input_tokens=acc.input_tokens + usage.input_tokens,
        output_tokens=acc.output_tokens + usage.output_tokens,
        cached_tokens=acc.cached_tokens + usage.cached_tokens,
        known_cost_microdollars=acc.known_cost_microdollars + (known or 0),
        unknown_cost_records=acc.unknown_cost_records + (0 if known is not None else 1),
    )


def aggregate_usage(
    records: Iterable[Mapping[str, object] | TokenUsage],
) -> UsageReport:
    """Aggregate usage records into a :class:`UsageReport`.

    ``records`` must be an iterable of mappings or :class:`TokenUsage`
    instances; a bare string, bytes or mapping is rejected.  An empty iterable
    gives an empty report with zero totals.
    """
    if isinstance(records, (str, bytes, bytearray, Mapping)) or not isinstance(
        records, Iterable
    ):
        raise TypeError("records must be an iterable of usage records")
    per_model: dict[str, ModelTotals] = {}
    overall = ModelTotals(model="*")
    for item in records:
        usage = item if isinstance(item, TokenUsage) else parse_usage_record(item)
        per_model[usage.model] = _add(
            per_model.get(usage.model, ModelTotals(model=usage.model)), usage
        )
        overall = _add(overall, usage)
    models = tuple(per_model[name] for name in sorted(per_model))
    return UsageReport(models=models, total=overall)
