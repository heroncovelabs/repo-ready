"""Aggregate model token-usage records into exact cost and cache statistics.

Inputs
------
:class:`TokenUsageRecord` describes one model call: the model name, input
tokens, output tokens, cached input tokens (a subset of input tokens) and the
cost in integer microdollars.  ``cost_microdollars=None`` means the cost is
unknown; such a record still contributes its tokens but is kept out of every
cost total.  :func:`record_from_mapping` builds a record from a plain mapping
and rejects unknown or missing keys.

Model
-----
* Costs are exact integer microdollars; no floats are involved.
* ``cache_hit_ratio`` is ``cached_input_tokens / input_tokens`` as an exact
  :class:`fractions.Fraction`, or ``None`` when there are no input tokens.
* Records with unknown cost are counted in ``unknown_cost_record_count`` and
  ``priced_record_count`` only counts the others.  ``total_cost_microdollars``
  is the sum over priced records only.
* Models are reported sorted by name, so output is deterministic.

Only the Python standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction

__all__ = [
    "ModelUsage",
    "TokenMeterReport",
    "TokenUsageRecord",
    "UsageTotals",
    "aggregate_usage",
    "record_from_mapping",
]

_REQUIRED_KEYS = frozenset({"model", "input_tokens", "output_tokens"})
_OPTIONAL_KEYS = frozenset({"cached_input_tokens", "cost_microdollars"})


def _check_int(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class TokenUsageRecord:
    """One model call. ``cost_microdollars`` of ``None`` means unknown cost."""

    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    cost_microdollars: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.model, str):
            raise TypeError(f"model must be a str, got {type(self.model).__name__}")
        if not self.model.strip():
            raise ValueError("model must be a non-empty string")
        _check_int("input_tokens", self.input_tokens)
        _check_int("output_tokens", self.output_tokens)
        _check_int("cached_input_tokens", self.cached_input_tokens)
        if self.cached_input_tokens > self.input_tokens:
            raise ValueError(
                "cached_input_tokens cannot exceed input_tokens "
                f"({self.cached_input_tokens} > {self.input_tokens})"
            )
        if self.cost_microdollars is not None:
            _check_int("cost_microdollars", self.cost_microdollars)


@dataclass(frozen=True)
class UsageTotals:
    """Sums over a set of records. Cost fields cover priced records only."""

    record_count: int = 0
    priced_record_count: int = 0
    unknown_cost_record_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    total_cost_microdollars: int = 0
    unknown_cost_input_tokens: int = 0
    unknown_cost_output_tokens: int = 0
    cache_hit_ratio: Fraction | None = field(default=None)


@dataclass(frozen=True)
class ModelUsage:
    """Totals for one model name."""

    model: str
    totals: UsageTotals


@dataclass(frozen=True)
class TokenMeterReport:
    """Overall totals plus per-model breakdown sorted by model name."""

    totals: UsageTotals
    models: tuple[ModelUsage, ...]


def record_from_mapping(mapping: Mapping[str, object]) -> TokenUsageRecord:
    """Build a :class:`TokenUsageRecord` from a plain mapping.

    Required keys: ``model``, ``input_tokens``, ``output_tokens``.
    Optional keys: ``cached_input_tokens`` (default 0) and
    ``cost_microdollars`` (default ``None``, meaning unknown cost).
    Unknown keys, missing keys and wrongly typed values are rejected.
    """
    if not isinstance(mapping, Mapping):
        raise TypeError(f"record must be a mapping, got {type(mapping).__name__}")
    for key in mapping:
        if not isinstance(key, str):
            raise TypeError(f"record keys must be str, got {type(key).__name__}")
    keys = set(mapping.keys())
    missing = _REQUIRED_KEYS - keys
    if missing:
        raise ValueError(f"record is missing keys: {sorted(missing)}")
    unknown = keys - _REQUIRED_KEYS - _OPTIONAL_KEYS
    if unknown:
        raise ValueError(f"record has unknown keys: {sorted(unknown)}")
    return TokenUsageRecord(
        model=mapping["model"],  # type: ignore[arg-type]
        input_tokens=mapping["input_tokens"],  # type: ignore[arg-type]
        output_tokens=mapping["output_tokens"],  # type: ignore[arg-type]
        cached_input_tokens=mapping.get("cached_input_tokens", 0),  # type: ignore[arg-type]
        cost_microdollars=mapping.get("cost_microdollars"),  # type: ignore[arg-type]
    )


@dataclass
class _Accumulator:
    record_count: int = 0
    priced: int = 0
    unpriced: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0
    cost: int = 0
    unknown_input: int = 0
    unknown_output: int = 0

    def add(self, record: TokenUsageRecord) -> None:
        self.record_count += 1
        self.input_tokens += record.input_tokens
        self.output_tokens += record.output_tokens
        self.cached_input_tokens += record.cached_input_tokens
        if record.cost_microdollars is None:
            self.unpriced += 1
            self.unknown_input += record.input_tokens
            self.unknown_output += record.output_tokens
        else:
            self.priced += 1
            self.cost += record.cost_microdollars

    def freeze(self) -> UsageTotals:
        ratio = (
            Fraction(self.cached_input_tokens, self.input_tokens)
            if self.input_tokens
            else None
        )
        return UsageTotals(
            record_count=self.record_count,
            priced_record_count=self.priced,
            unknown_cost_record_count=self.unpriced,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            cached_input_tokens=self.cached_input_tokens,
            total_cost_microdollars=self.cost,
            unknown_cost_input_tokens=self.unknown_input,
            unknown_cost_output_tokens=self.unknown_output,
            cache_hit_ratio=ratio,
        )


def aggregate_usage(records: Iterable[TokenUsageRecord]) -> TokenMeterReport:
    """Aggregate records overall and per model.

    ``records`` must be an iterable of :class:`TokenUsageRecord`; a single
    record, a mapping, a string, or ``None`` is rejected with ``TypeError``.
    An empty iterable yields zero totals and no model entries.
    """
    if records is None or isinstance(records, (str, bytes, Mapping, TokenUsageRecord)):
        raise TypeError(
            "records must be an iterable of TokenUsageRecord, "
            f"got {type(records).__name__}"
        )
    try:
        items = list(records)
    except TypeError as exc:
        raise TypeError("records must be an iterable of TokenUsageRecord") from exc
    for index, item in enumerate(items):
        if not isinstance(item, TokenUsageRecord):
            raise TypeError(
                f"records[{index}] must be a TokenUsageRecord, "
                f"got {type(item).__name__}"
            )

    overall = _Accumulator()
    per_model: dict[str, _Accumulator] = {}
    for record in items:
        overall.add(record)
        per_model.setdefault(record.model, _Accumulator()).add(record)

    models = tuple(
        ModelUsage(model=name, totals=per_model[name].freeze())
        for name in sorted(per_model)
    )
    return TokenMeterReport(totals=overall.freeze(), models=models)
