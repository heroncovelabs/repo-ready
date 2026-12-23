"""Smooth weighted round-robin item selection.

Pure standard library. Every selection adds each item's weight to its running
score, picks the item with the highest score and subtracts the total weight
from the winner. Over any cycle of ``sum(weights)`` picks, each item is chosen
exactly ``weight`` times, and heavy items are interleaved with light ones
instead of being served in one burst.

Ties go to the item whose name sorts first, so the sequence depends only on the
names and weights, never on the order in which they were supplied.

Weights must be positive integers. Zero is rejected rather than treated as
"never pick", as are negative numbers, floats and booleans.
"""

from __future__ import annotations

from collections.abc import Mapping

__all__ = ["SmoothWeightedRoundRobin", "pick_sequence"]


def _validate(weights: Mapping[str, int]) -> dict[str, int]:
    """Return a name-sorted private copy of ``weights`` or raise."""
    if not isinstance(weights, Mapping):
        raise TypeError("weights must be a mapping of item name to weight")
    if not weights:
        raise ValueError("weights must not be empty")
    for name, weight in weights.items():
        if not isinstance(name, str):
            raise TypeError(f"item name must be a str, got {type(name).__name__}")
        if isinstance(weight, bool) or not isinstance(weight, int):
            raise TypeError(f"weight for {name!r} must be an int")
        if weight <= 0:
            raise ValueError(f"weight for {name!r} must be positive, got {weight}")
    return {name: weights[name] for name in sorted(weights)}


class SmoothWeightedRoundRobin:
    """Stateful picker over a fixed set of weighted items.

    The weights are copied on construction, so later changes to the caller's
    mapping have no effect. Instances are not thread-safe.
    """

    def __init__(self, weights: Mapping[str, int]) -> None:
        self._weights = _validate(weights)
        self._total = sum(self._weights.values())
        self._current = dict.fromkeys(self._weights, 0)

    def pick(self) -> str:
        """Advance the schedule by one step and return the chosen item."""
        for name, weight in self._weights.items():
            self._current[name] += weight
        # max() keeps the first of equal scores; keys are in name order.
        chosen = max(self._current, key=self._current.__getitem__)
        self._current[chosen] -= self._total
        return chosen

    def reset(self) -> None:
        """Restart the schedule from its first pick."""
        self._current = dict.fromkeys(self._weights, 0)


def pick_sequence(weights: Mapping[str, int], count: int) -> list[str]:
    """Return the first ``count`` picks of a fresh schedule over ``weights``."""
    if isinstance(count, bool) or not isinstance(count, int):
        raise TypeError("count must be an int")
    if count < 0:
        raise ValueError(f"count must not be negative, got {count}")
    picker = SmoothWeightedRoundRobin(weights)
    return [picker.pick() for _ in range(count)]
