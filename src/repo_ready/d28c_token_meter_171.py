"""Aggregate model token usage records into per-model and overall totals.

Pure standard library.  :func:`aggregate_usage` takes usage records, either
:class:`UsageRecord` instances or mappings with:

- ``model``: the model name, required non-empty string;
- ``input_tokens``: prompt tokens, required non-negative integer;
- ``output_tokens``: completion tokens, required non-negative integer;
- ``cached_input_tokens``: prompt tokens served from cache, optional
  non-negative integer no greater than ``input_tokens`` (default ``0``);
- ``cost_microdollars``: the record's cost in integer microdollars, optional;
  ``None`` or absent means the cost is unknown.

Costs are summed as exact integers.  Records with an unknown cost still count
towards token totals but never towards ``cost_microdollars``; they are tallied
separately in ``unknown_cost_records`` and ``unknown_cost_models`` so a
partial cost is never mistaken for a complete one.

Per-model results are ordered by model name, so the output is deterministic
and independent of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "ModelUsage",
    "TokenMeterReport",
    "UsageRecord",
    "aggregate_usage",
    "parse_usage_record",
]

_FIELDS = frozenset(
    {"model", "input_tokens", "output_tokens", "cached_input_tokens", "cost_microdollars"}
)


def _check_count(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    if value < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    return value


def _ratio(cached: int, total: int) -> float:
    return cached / total if total else 0.0


@dataclass(frozen=True)
class UsageRecord:
    """One validated usage record; ``cost_microdollars`` is ``None`` if unknown."""

    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    cost_microdollars: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError(f"model must be a non-empty string, got {self.model!r}")
        if self.model != self.model.strip():
            object.__setattr__(self, "model", self.model.strip())
        _check_count(self.input_tokens, "input_tokens")
        _check_count(self.output_tokens, "output_tokens")
        _check_count(self.cached_input_tokens, "cached_input_tokens")
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError(
                f"cached_input_tokens ({self.cached_input_tokens}) exceeds "
                f"input_tokens ({self.input_tokens})"
            )
        if self.cost_microdollars is not None:
            _check_count(self.cost_microdollars, "cost_microdollars")


@dataclass(frozen=True)
class ModelUsage:
    """Totals for one model; ``cost_microdollars`` covers known-cost records only."""

    model: str
    records: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cost_microdollars: int
    unknown_cost_records: int

    @property
    def cache_hit_ratio(self) -> float:
        """Share of input tokens served from cache, ``0.0`` without input."""
        return _ratio(self.cached_input_tokens, self.input_tokens)

    @property
    def cost_is_complete(self) -> bool:
        return self.unknown_cost_records == 0


@dataclass(frozen=True)
class TokenMeterReport:
    """Overall totals plus per-model usage ordered by model name."""

    models: tuple[ModelUsage, ...]
    records: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cost_microdollars: int
    unknown_cost_records: int
    unknown_cost_models: tuple[str, ...]

    @property
    def cache_hit_ratio(self) -> float:
        """Share of input tokens served from cache, ``0.0`` without input."""
        return _ratio(self.cached_input_tokens, self.input_tokens)

    @property
    def cost_is_complete(self) -> bool:
        return self.unknown_cost_records == 0


def parse_usage_record(item: Mapping[str, object]) -> UsageRecord:
    """Validate ``item`` and return it as a :class:`UsageRecord`.

    Raises :class:`ValueError` when ``item`` is not a mapping, has unknown or
    missing fields, or holds an invalid value.
    """
    if not isinstance(item, Mapping):
        raise ValueError(f"usage record must be a mapping, got {item!r}")
    unknown = sorted(str(key) for key in item if key not in _FIELDS)
    if unknown:
        raise ValueError(f"usage record has unknown fields: {', '.join(unknown)}")
    for field in ("model", "input_tokens", "output_tokens"):
        if field not in item:
            raise ValueError(f"usage record is missing {field}")
    return UsageRecord(
        model=item["model"],  # type: ignore[arg-type]
        input_tokens=item["input_tokens"],  # type: ignore[arg-type]
        output_tokens=item["output_tokens"],  # type: ignore[arg-type]
        cached_input_tokens=item.get("cached_input_tokens", 0),  # type: ignore[arg-type]
        cost_microdollars=item.get("cost_microdollars"),  # type: ignore[arg-type]
    )


def _model_usage(model: str, records: list[UsageRecord]) -> ModelUsage:
    return ModelUsage(
        model=model,
        records=len(records),
        input_tokens=sum(r.input_tokens for r in records),
        output_tokens=sum(r.output_tokens for r in records),
        cached_input_tokens=sum(r.cached_input_tokens for r in records),
        cost_microdollars=sum(r.cost_microdollars or 0 for r in records),
        unknown_cost_records=sum(r.cost_microdollars is None for r in records),
    )


def aggregate_usage(records: Iterable[UsageRecord | Mapping[str, object]]) -> TokenMeterReport:
    """Return per-model and overall token and cost totals for ``records``.

    Raises :class:`ValueError` naming the offending record's index when a
    record is malformed.
    """
    by_model: dict[str, list[UsageRecord]] = {}
    for index, item in enumerate(records):
        try:
            record = item if isinstance(item, UsageRecord) else parse_usage_record(item)
        except ValueError as exc:
            raise ValueError(f"record {index}: {exc}") from None
        by_model.setdefault(record.model, []).append(record)

    models = tuple(_model_usage(name, by_model[name]) for name in sorted(by_model))
    return TokenMeterReport(
        models=models,
        records=sum(m.records for m in models),
        input_tokens=sum(m.input_tokens for m in models),
        output_tokens=sum(m.output_tokens for m in models),
        cached_input_tokens=sum(m.cached_input_tokens for m in models),
        cost_microdollars=sum(m.cost_microdollars for m in models),
        unknown_cost_records=sum(m.unknown_cost_records for m in models),
        unknown_cost_models=tuple(m.model for m in models if m.unknown_cost_records),
    )
