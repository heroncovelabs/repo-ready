"""Smooth weighted round-robin selection of named items.

Pure standard library.  :class:`SmoothWeightedRoundRobin` is built from a
mapping of item name to positive integer weight.  Each call to
:meth:`SmoothWeightedRoundRobin.next_item` adds every item's weight to its
running score, picks the item with the highest score, and subtracts the total
weight from the picked item's score.  Over every block of ``total weight``
picks each item is chosen exactly ``weight`` times, and the picks are spread
out evenly rather than run in bursts (``{"a": 5, "b": 1, "c": 1}`` yields
``a, a, b, a, c, a, a``).

Ties on score are broken by item name in ascending order, so the output
depends only on the weights and never on the mapping's insertion order.

Invalid input is rejected up front:

- the weights must be a non-empty mapping (``TypeError`` if not a mapping);
- item names must be non-empty strings (``ValueError``);
- weights must be integers (``TypeError`` for floats, bools and others);
- weights must be strictly positive (``ValueError`` for zero or negative).

:meth:`SmoothWeightedRoundRobin.pick` requires a non-negative integer count.
"""

from __future__ import annotations

from collections.abc import Mapping

__all__ = ["SmoothWeightedRoundRobin"]


def _validate_weights(weights: Mapping[str, int]) -> dict[str, int]:
    if not isinstance(weights, Mapping):
        raise TypeError(f"weights must be a mapping, got {type(weights).__name__}")
    if not weights:
        raise ValueError("weights must not be empty")
    validated: dict[str, int] = {}
    for name, weight in weights.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"item name must be a non-empty string, got {name!r}")
        if isinstance(weight, bool) or not isinstance(weight, int):
            raise TypeError(f"weight for {name!r} must be an int, got {weight!r}")
        if weight == 0:
            raise ValueError(f"weight for {name!r} must be positive, got zero")
        if weight < 0:
            raise ValueError(f"weight for {name!r} must be positive, got {weight}")
        validated[name] = weight
    return validated


class SmoothWeightedRoundRobin:
    """Stateful picker that yields item names in smooth weighted order."""

    def __init__(self, weights: Mapping[str, int]) -> None:
        self._weights = _validate_weights(weights)
        self._names = tuple(sorted(self._weights))
        self._total = sum(self._weights.values())
        self._current: dict[str, int] = {}
        self.reset()

    @property
    def names(self) -> tuple[str, ...]:
        """Item names in ascending order (the tie-breaking order)."""
        return self._names

    @property
    def total_weight(self) -> int:
        """Sum of all item weights; one full cycle is this many picks."""
        return self._total

    def reset(self) -> None:
        """Restart the rotation from its initial state."""
        self._current = dict.fromkeys(self._names, 0)

    def next_item(self) -> str:
        """Return the next item name in the smooth weighted rotation."""
        chosen = self._names[0]
        for name in self._names:
            self._current[name] += self._weights[name]
            if self._current[name] > self._current[chosen]:
                chosen = name
        self._current[chosen] -= self._total
        return chosen

    def pick(self, count: int) -> list[str]:
        """Return the next ``count`` item names; ``count`` may be zero."""
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"count must be an int, got {count!r}")
        if count < 0:
            raise ValueError(f"count must not be negative, got {count}")
        return [self.next_item() for _ in range(count)]
