"""Aggregate model token usage with exact integer microdollar costs.

Each :class:`UsageRecord` describes one model call: prompt tokens, how many of
those prompt tokens were served from the provider cache, completion tokens and
an optional cost in integer microdollars (``None`` when the cost is unknown).

:func:`aggregate_usage` groups records by model name and returns a
:class:`UsageSummary` with per-model and overall totals.  Costs are summed as
exact Python integers.  Records whose cost is unknown still contribute their
tokens, but they are counted separately and never add to a cost total, so an
unknown price can not silently distort a known one.  Output is sorted by model
name, so identical input always yields identical output.

Only the standard library is used.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

__all__ = [
    "ModelUsage",
    "UsageRecord",
    "UsageSummary",
    "aggregate_usage",
    "cache_hit_ratio",
]


def _check_int(name: str, value: object, *, minimum: int = 0) -> int:
    # bool is a subclass of int, so it has to be rejected explicitly.
    if type(value) is not int:
        raise TypeError(f"{name} must be an int, not {type(value).__name__}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


@dataclass(frozen=True)
class UsageRecord:
    """One model call.

    ``cached_prompt_tokens`` counts the prompt tokens served from cache and
    must not exceed ``prompt_tokens``.  ``cost_microdollars`` is ``None`` when
    the price of the call is unknown.
    """

    model: str
    prompt_tokens: int
    cached_prompt_tokens: int
    completion_tokens: int
    cost_microdollars: int | None

    def __post_init__(self) -> None:
        if type(self.model) is not str:
            raise TypeError(f"model must be a str, not {type(self.model).__name__}")
        if not self.model.strip():
            raise ValueError("model must not be empty")
        _check_int("prompt_tokens", self.prompt_tokens)
        _check_int("cached_prompt_tokens", self.cached_prompt_tokens)
        _check_int("completion_tokens", self.completion_tokens)
        if self.cached_prompt_tokens > self.prompt_tokens:
            raise ValueError("cached_prompt_tokens must not exceed prompt_tokens")
        if self.cost_microdollars is not None:
            _check_int("cost_microdollars", self.cost_microdollars)


@dataclass(frozen=True)
class ModelUsage:
    """Totals for one model.

    ``cost_microdollars`` sums only the records with a known cost.
    ``cache_hit_ratio`` is ``cached_prompt_tokens / prompt_tokens`` or ``None``
    when there were no prompt tokens.
    """

    model: str
    record_count: int
    prompt_tokens: int
    cached_prompt_tokens: int
    completion_tokens: int
    cost_microdollars: int
    unknown_cost_records: int

    @property
    def cache_hit_ratio(self) -> float | None:
        return cache_hit_ratio(self.cached_prompt_tokens, self.prompt_tokens)


@dataclass(frozen=True)
class UsageSummary:
    """Per-model rows (sorted by model name) plus overall totals."""

    models: tuple[ModelUsage, ...] = field(default_factory=tuple)

    @property
    def record_count(self) -> int:
        return sum(row.record_count for row in self.models)

    @property
    def prompt_tokens(self) -> int:
        return sum(row.prompt_tokens for row in self.models)

    @property
    def cached_prompt_tokens(self) -> int:
        return sum(row.cached_prompt_tokens for row in self.models)

    @property
    def completion_tokens(self) -> int:
        return sum(row.completion_tokens for row in self.models)

    @property
    def cost_microdollars(self) -> int:
        return sum(row.cost_microdollars for row in self.models)

    @property
    def unknown_cost_records(self) -> int:
        return sum(row.unknown_cost_records for row in self.models)

    @property
    def cache_hit_ratio(self) -> float | None:
        return cache_hit_ratio(self.cached_prompt_tokens, self.prompt_tokens)


def cache_hit_ratio(cached_tokens: int, prompt_tokens: int) -> float | None:
    """Return ``cached_tokens / prompt_tokens``, or ``None`` if there are no prompt tokens."""
    _check_int("cached_tokens", cached_tokens)
    _check_int("prompt_tokens", prompt_tokens)
    if cached_tokens > prompt_tokens:
        raise ValueError("cached_tokens must not exceed prompt_tokens")
    if prompt_tokens == 0:
        return None
    return cached_tokens / prompt_tokens


def aggregate_usage(records: Iterable[UsageRecord]) -> UsageSummary:
    """Aggregate ``records`` per model.

    An empty iterable gives an empty summary.  Raises ``TypeError`` if
    ``records`` is not iterable or holds a non-``UsageRecord`` item.
    """
    if records is None or isinstance(records, (str, bytes, bytearray)):
        raise TypeError("records must be an iterable of UsageRecord")
    try:
        iterator = iter(records)
    except TypeError as exc:
        raise TypeError("records must be an iterable of UsageRecord") from exc

    grouped: dict[str, dict[str, int]] = {}
    for item in iterator:
        if type(item) is not UsageRecord:
            raise TypeError(f"expected UsageRecord, got {type(item).__name__}")
        bucket = grouped.setdefault(
            item.model,
            {
                "record_count": 0,
                "prompt_tokens": 0,
                "cached_prompt_tokens": 0,
                "completion_tokens": 0,
                "cost_microdollars": 0,
                "unknown_cost_records": 0,
            },
        )
        bucket["record_count"] += 1
        bucket["prompt_tokens"] += item.prompt_tokens
        bucket["cached_prompt_tokens"] += item.cached_prompt_tokens
        bucket["completion_tokens"] += item.completion_tokens
        if item.cost_microdollars is None:
            bucket["unknown_cost_records"] += 1
        else:
            bucket["cost_microdollars"] += item.cost_microdollars

    rows = tuple(
        ModelUsage(model=model, **grouped[model]) for model in sorted(grouped)
    )
    return UsageSummary(models=rows)
