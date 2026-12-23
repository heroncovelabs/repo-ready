"""Smooth weighted round-robin selection with deterministic tie-breaking.

Pure standard library.  :class:`SmoothWeightedRoundRobin` takes a mapping of
item name to positive integer weight and yields item names so that each item
is picked in proportion to its weight, interleaved as evenly as possible.

The algorithm is the "smooth" variant used by nginx:

1. every item's current score grows by its weight;
2. the item with the highest current score is picked (ties go to the item
   whose name sorts first);
3. the picked item's score drops by the total weight of all items.

Given the same weights the sequence is always identical.  Weights must be
integers greater than zero: booleans, floats and non-integers raise
:class:`TypeError`, while zero and negative weights raise :class:`ValueError`.
"""

from __future__ import annotations

from collections.abc import Mapping

__all__ = ["SmoothWeightedRoundRobin", "smooth_weighted_sequence"]


def _validate_weights(weights: Mapping[str, int]) -> dict[str, int]:
    if not isinstance(weights, Mapping):
        raise TypeError(f"weights must be a mapping, got {type(weights).__name__}")
    if not weights:
        raise ValueError("at least one item with a weight is required")
    validated: dict[str, int] = {}
    for name, weight in weights.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"item name must be a non-empty string, got {name!r}")
        if isinstance(weight, bool) or not isinstance(weight, int):
            raise TypeError(f"weight for {name!r} must be an integer, got {weight!r}")
        if weight <= 0:
            raise ValueError(f"weight for {name!r} must be greater than zero, got {weight}")
        validated[name] = weight
    return validated


def _validate_count(count: object) -> int:
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError(f"count must be an integer, got {count!r}")
    if count < 0:
        raise ValueError(f"count must not be negative, got {count}")
    return count


class SmoothWeightedRoundRobin:
    """Stateful picker that cycles through items in smooth weighted order."""

    def __init__(self, weights: Mapping[str, int]) -> None:
        validated = _validate_weights(weights)
        # Tie-breaking order: item names sorted ascending.
        self._names: tuple[str, ...] = tuple(sorted(validated))
        self._weights: dict[str, int] = validated
        self._total: int = sum(validated.values())
        self._current: dict[str, int] = dict.fromkeys(self._names, 0)

    @property
    def items(self) -> tuple[str, ...]:
        """Item names in tie-breaking order (ascending)."""
        return self._names

    @property
    def total_weight(self) -> int:
        """Sum of all item weights."""
        return self._total

    def next(self) -> str:
        """Return the next item in the smooth weighted sequence."""
        for name in self._names:
            self._current[name] += self._weights[name]
        # max() returns the first maximal element, so ties go to the smallest name.
        chosen = max(self._names, key=lambda name: self._current[name])
        self._current[chosen] -= self._total
        return chosen

    def take(self, count: int) -> list[str]:
        """Return the next ``count`` items, advancing the picker by that many."""
        size = _validate_count(count)
        return [self.next() for _ in range(size)]

    def reset(self) -> None:
        """Forget all history so the sequence starts again from the beginning."""
        self._current = dict.fromkeys(self._names, 0)


def smooth_weighted_sequence(weights: Mapping[str, int], count: int) -> list[str]:
    """Return the first ``count`` items of a fresh smooth weighted round-robin."""
    return SmoothWeightedRoundRobin(weights).take(count)
