"""Smooth weighted round-robin selection (nginx style).

Each step adds every item's weight to its running score, picks the item with
the highest score and subtracts the total weight from the winner.  Ties go to
the item that appears first in the input, so output is fully deterministic.
Weights must be positive integers; zero, negative, boolean and non-integer
weights are rejected.
"""

from __future__ import annotations

from collections.abc import Mapping


class WeightedPickerError(ValueError):
    """Raised for invalid items, weights or counts."""


class WeightedRoundRobinPicker:
    """Stateful picker; call :meth:`next` repeatedly."""

    def __init__(self, weights: Mapping[str, int]) -> None:
        if not isinstance(weights, Mapping):
            raise WeightedPickerError("weights must be a mapping of item to weight")
        if not weights:
            raise WeightedPickerError("weights must not be empty")
        items: list[str] = []
        values: list[int] = []
        for item, weight in weights.items():
            if not isinstance(item, str) or not item:
                raise WeightedPickerError(f"invalid item: {item!r}")
            if isinstance(weight, bool) or not isinstance(weight, int):
                raise WeightedPickerError(f"weight for {item!r} must be an integer")
            if weight == 0:
                raise WeightedPickerError(f"zero weight for {item!r}")
            if weight < 0:
                raise WeightedPickerError(f"negative weight for {item!r}")
            items.append(item)
            values.append(weight)
        self._items = items
        self._weights = values
        self._current = [0] * len(items)
        self._total = sum(values)

    def next(self) -> str:
        """Return the next item."""
        best = 0
        for i, w in enumerate(self._weights):
            self._current[i] += w
            if self._current[i] > self._current[best]:
                best = i
        self._current[best] -= self._total
        return self._items[best]


def pick_sequence(weights: Mapping[str, int], count: int) -> list[str]:
    """Return the first ``count`` picks for ``weights``."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise WeightedPickerError("count must be an integer")
    if count < 0:
        raise WeightedPickerError("count must not be negative")
    picker = WeightedRoundRobinPicker(weights)
    return [picker.next() for _ in range(count)]
