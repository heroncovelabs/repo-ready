"""Aggregate model token usage into exact integer microdollar totals.

Pure standard library (variant d28c-031).  The public entry point is
:func:`aggregate_token_usage`, which takes usage records as
:class:`TokenUsageRecord` instances or mappings with the same keys:

- ``model``: non-empty model name, required;
- ``input_tokens``: non-negative int, required;
- ``output_tokens``: non-negative int, required;
- ``cached_input_tokens``: non-negative int, optional (default 0), at most
  ``input_tokens``;
- ``cost_microdollars``: non-negative int, or ``None`` when the cost is
  unknown (the default).

Costs are integers in microdollars, so totals are exact.  Records with an
unknown cost are counted in the token totals but never contribute to the cost
total; they are isolated in ``unknown_cost_records`` instead.

Results are deterministic: per-model summaries are sorted by model name.
Invalid input raises :class:`TokenMeterError` (a ``ValueError``) and wrong
types raise ``TypeError``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

__all__ = [
    "TokenMeterError",
    "TokenUsageRecord",
    "ModelUsageSummary",
    "TokenUsageReport",
    "record_from_mapping",
    "aggregate_token_usage",
]


class TokenMeterError(ValueError):
    """Raised when a usage record or argument has an invalid value."""


_RECORD_KEYS = frozenset(
    {"model", "input_tokens", "output_tokens", "cached_input_tokens", "cost_microdollars"}
)
_REQUIRED_KEYS = frozenset({"model", "input_tokens", "output_tokens"})


def _check_int(name: str, value: object, *, allow_none: bool = False) -> int | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__}")
    if value < 0:
        raise TokenMeterError(f"{name} must be non-negative, got {value}")
    return value


def _check_model(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"model must be a str, got {type(value).__name__}")
    if not value.strip():
        raise TokenMeterError("model must be a non-empty string")
    return value


@dataclass(frozen=True)
class TokenUsageRecord:
    """One model usage observation, validated on construction."""

    model: str
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int = 0
    cost_microdollars: int | None = None

    def __post_init__(self) -> None:
        _check_model(self.model)
        _check_int("input_tokens", self.input_tokens)
        _check_int("output_tokens", self.output_tokens)
        _check_int("cached_input_tokens", self.cached_input_tokens)
        _check_int("cost_microdollars", self.cost_microdollars, allow_none=True)
        if self.cached_input_tokens > self.input_tokens:
            raise TokenMeterError(
                "cached_input_tokens cannot exceed input_tokens "
                f"({self.cached_input_tokens} > {self.input_tokens})"
            )


@dataclass(frozen=True)
class ModelUsageSummary:
    """Aggregated usage for one model.

    ``cost_microdollars`` sums only the records whose cost is known;
    ``unknown_cost_records`` counts the records excluded from it.
    ``cache_hit_ratio`` is ``cached_input_tokens / input_tokens`` or ``None``
    when no input tokens were recorded.
    """

    model: str
    record_count: int
    input_tokens: int
    output_tokens: int
    cached_input_tokens: int
    cost_microdollars: int
    unknown_cost_records: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cache_hit_ratio(self) -> float | None:
        if self.input_tokens == 0:
            return None
        return self.cached_input_tokens / self.input_tokens


@dataclass(frozen=True)
class TokenUsageReport:
    """Overall totals plus per-model summaries sorted by model name."""

    models: tuple[ModelUsageSummary, ...] = field(default_factory=tuple)

    @property
    def record_count(self) -> int:
        return sum(m.record_count for m in self.models)

    @property
    def input_tokens(self) -> int:
        return sum(m.input_tokens for m in self.models)

    @property
    def output_tokens(self) -> int:
        return sum(m.output_tokens for m in self.models)

    @property
    def cached_input_tokens(self) -> int:
        return sum(m.cached_input_tokens for m in self.models)

    @property
    def cost_microdollars(self) -> int:
        return sum(m.cost_microdollars for m in self.models)

    @property
    def unknown_cost_records(self) -> int:
        return sum(m.unknown_cost_records for m in self.models)

    @property
    def cache_hit_ratio(self) -> float | None:
        total_input = self.input_tokens
        if total_input == 0:
            return None
        return self.cached_input_tokens / total_input


def record_from_mapping(data: object) -> TokenUsageRecord:
    """Build a :class:`TokenUsageRecord` from a mapping, validating every key."""
    if not isinstance(data, Mapping):
        raise TypeError(f"usage record must be a mapping, got {type(data).__name__}")
    unknown = set(data.keys()) - _RECORD_KEYS
    if unknown:
        names = ", ".join(sorted(str(k) for k in unknown))
        raise TokenMeterError(f"unknown usage record keys: {names}")
    missing = _REQUIRED_KEYS - set(data.keys())
    if missing:
        names = ", ".join(sorted(missing))
        raise TokenMeterError(f"usage record is missing keys: {names}")
    return TokenUsageRecord(
        model=data["model"],
        input_tokens=data["input_tokens"],
        output_tokens=data["output_tokens"],
        cached_input_tokens=data.get("cached_input_tokens", 0),
        cost_microdollars=data.get("cost_microdollars"),
    )


def aggregate_token_usage(records: Iterable[object]) -> TokenUsageReport:
    """Aggregate usage records into a :class:`TokenUsageReport`.

    ``records`` must be an iterable (not a string or mapping) whose items are
    :class:`TokenUsageRecord` instances or mappings accepted by
    :func:`record_from_mapping`.  An empty iterable yields an empty report.
    """
    if isinstance(records, (str, bytes, Mapping)) or not isinstance(records, Iterable):
        raise TypeError(
            f"records must be an iterable of usage records, got {type(records).__name__}"
        )

    buckets: dict[str, dict[str, int]] = {}
    for item in records:
        if isinstance(item, TokenUsageRecord):
            record = item
        else:
            record = record_from_mapping(item)
        bucket = buckets.setdefault(
            record.model,
            {
                "record_count": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "cached_input_tokens": 0,
                "cost_microdollars": 0,
                "unknown_cost_records": 0,
            },
        )
        bucket["record_count"] += 1
        bucket["input_tokens"] += record.input_tokens
        bucket["output_tokens"] += record.output_tokens
        bucket["cached_input_tokens"] += record.cached_input_tokens
        if record.cost_microdollars is None:
            bucket["unknown_cost_records"] += 1
        else:
            bucket["cost_microdollars"] += record.cost_microdollars

    summaries = tuple(
        ModelUsageSummary(model=name, **buckets[name]) for name in sorted(buckets)
    )
    return TokenUsageReport(models=summaries)
