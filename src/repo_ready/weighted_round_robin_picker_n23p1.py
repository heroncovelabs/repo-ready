"""Smooth weighted round-robin selection (nginx style) with deterministic ties.

Each round every entry's current weight grows by its configured weight, the
entry with the highest current weight is picked (ties go to the entry listed
first), and the picked entry's current weight drops by the total weight.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Generic, TypeVar

T = TypeVar("T")


class WeightedPickerError(ValueError):
    """Raised for invalid items, weights or counts."""


def _validate(entries: Sequence[tuple[T, int]]) -> None:
    if isinstance(entries, (str, bytes)) or not isinstance(entries, Sequence):
        raise WeightedPickerError("entries must be a sequence of (item, weight) pairs")
    if not entries:
        raise WeightedPickerError("entries must not be empty")
    for entry in entries:
        if not isinstance(entry, tuple) or len(entry) != 2:
            raise WeightedPickerError("each entry must be an (item, weight) tuple")
        weight = entry[1]
        if isinstance(weight, bool) or not isinstance(weight, int):
            raise WeightedPickerError(f"weight must be an integer: {weight!r}")
        if weight == 0:
            raise WeightedPickerError(f"zero weight is not allowed: {entry[0]!r}")
        if weight < 0:
            raise WeightedPickerError(f"negative weight is not allowed: {entry[0]!r}")


class SmoothWeightedPicker(Generic[T]):
    """Stateful smooth weighted round-robin picker."""

    def __init__(self, entries: Sequence[tuple[T, int]]) -> None:
        _validate(entries)
        self._items: list[T] = [item for item, _ in entries]
        self._weights: list[int] = [weight for _, weight in entries]
        self._current: list[int] = [0] * len(entries)
        self._total: int = sum(self._weights)

    def next(self) -> T:
        """Return the next item in the schedule."""
        best = 0
        for i, weight in enumerate(self._weights):
            self._current[i] += weight
            if self._current[i] > self._current[best]:
                best = i
        self._current[best] -= self._total
        return self._items[best]


def pick_sequence(entries: Sequence[tuple[T, int]], count: int) -> list[T]:
    """Return the first ``count`` picks for ``entries``."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise WeightedPickerError(f"count must be an integer: {count!r}")
    if count < 0:
        raise WeightedPickerError("count must not be negative")
    picker = SmoothWeightedPicker(entries)
    return [picker.next() for _ in range(count)]
