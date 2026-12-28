"""Aggregate model token usage records into exact per-model totals.

Pure standard library.  :func:`aggregate_usage` takes usage records as
mappings with:

- ``model``: the model identifier, a non-empty string, required;
- ``input_tokens``: prompt tokens, including cached ones, required;
- ``output_tokens``: completion tokens, required;
- ``cached_input_tokens``: prompt tokens served from cache, optional,
  defaults to ``0`` and may not exceed ``input_tokens``;
- ``cost_microdollars``: the record's cost in integer microdollars
  (millionths of a dollar), optional; ``None`` or absent means unknown.

Token counts and costs must be non-negative integers (``bool`` is rejected)
and any other key is an error, so malformed records fail loudly instead of
being silently miscounted.

Costs are summed as integers, so totals are exact.  Records of unknown cost
are isolated: their tokens are still counted, but they never contribute to
``cost_microdollars``; they are tallied in ``unknown_cost_records`` instead,
and the models they belong to are listed in ``unknown_cost_models``.

Per-model totals are ordered by model name, so the output is deterministic
regardless of input order.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

__all__ = [
    "MeterReport",
    "ModelTotals",
    "TokenUsage",
    "aggregate_usage",
    "parse_usage",
]

_TOKEN_FIELDS = ("input_tokens", "output_tokens")
_OPTIONAL_FIELDS = ("cached_input_tokens", "cost_microdollars")
_ALLOWED_FIELDS = frozenset(("model", *_TOKEN_FIELDS, *_OPTIONAL_FIELDS))


@dataclass(frozen=True)
class TokenUsage:
    """One validated usage record; ``cost_microdollars`` is ``None`` if unknown."""

    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    cost_microdollars: int | None = None


@dataclass(frozen=True)
class ModelTotals:
    """Summed usage of one model, or of all models in :attr:`MeterReport.total`."""

    model: str
    records: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost_microdollars: int = 0
    unknown_cost_records: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cache_hit_ratio(self) -> float | None:
        """Share of input tokens served from cache, ``None`` without input."""
        if self.input_tokens == 0:
            return None
        return self.cached_input_tokens / self.input_tokens

    def add(self, usage: TokenUsage) -> ModelTotals:
        """Return these totals with ``usage`` folded in."""
        known = usage.cost_microdollars is not None
        return ModelTotals(
            model=self.model,
            records=self.records + 1,
            input_tokens=self.input_tokens + usage.input_tokens,
            output_tokens=self.output_tokens + usage.output_tokens,
            cached_input_tokens=self.cached_input_tokens + usage.cached_input_tokens,
            cost_microdollars=self.cost_microdollars + (usage.cost_microdollars or 0),
            unknown_cost_records=self.unknown_cost_records + (not known),
        )


@dataclass(frozen=True)
class MeterReport:
    """Aggregated usage: per-model totals sorted by model, and the grand total."""

    models: tuple[ModelTotals, ...]
    total: ModelTotals

    @property
    def unknown_cost_models(self) -> tuple[str, ...]:
        """Models with at least one record of unknown cost, sorted by name."""
        return tuple(m.model for m in self.models if m.unknown_cost_records)


def _non_negative_int(value: object, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer, got {value!r}")
    if value < 0:
        raise ValueError(f"{field} must be non-negative, got {value!r}")
    return value


def parse_usage(record: Mapping[str, object]) -> TokenUsage:
    """Validate one usage mapping and return it as a :class:`TokenUsage`.

    Raises :class:`ValueError` when the record is not a mapping, has unknown
    or missing fields, or holds a value of the wrong type or range.
    """
    if not isinstance(record, Mapping):
        raise ValueError(f"usage record must be a mapping, got {record!r}")
    unknown = sorted(str(key) for key in record if key not in _ALLOWED_FIELDS)
    if unknown:
        raise ValueError(f"usage record has unknown fields: {', '.join(unknown)}")

    model = record.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError(f"usage record has no model: {dict(record)!r}")
    model = model.strip()

    for field in _TOKEN_FIELDS:
        if field not in record:
            raise ValueError(f"{model} usage record is missing {field}")
    input_tokens = _non_negative_int(record["input_tokens"], f"{model} input_tokens")
    output_tokens = _non_negative_int(record["output_tokens"], f"{model} output_tokens")
    cached = _non_negative_int(
        record.get("cached_input_tokens", 0), f"{model} cached_input_tokens"
    )
    if cached > input_tokens:
        raise ValueError(
            f"{model} cached_input_tokens ({cached}) exceeds input_tokens ({input_tokens})"
        )

    cost = record.get("cost_microdollars")
    if cost is not None:
        cost = _non_negative_int(cost, f"{model} cost_microdollars")

    return TokenUsage(
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cached_input_tokens=cached,
        cost_microdollars=cost,
    )


def aggregate_usage(records: Iterable[Mapping[str, object]]) -> MeterReport:
    """Validate ``records`` with :func:`parse_usage` and sum them per model.

    An empty input yields no models and an all-zero total.  Raises
    :class:`ValueError` on the first malformed record.
    """
    per_model: dict[str, ModelTotals] = {}
    total = ModelTotals(model="*")
    for record in records:
        usage = parse_usage(record)
        per_model[usage.model] = per_model.get(usage.model, ModelTotals(usage.model)).add(usage)
        total = total.add(usage)
    models = tuple(per_model[name] for name in sorted(per_model))
    return MeterReport(models=models, total=total)
