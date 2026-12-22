"""Smooth weighted round-robin item selection.

``WeightedRoundRobinPicker`` implements the smooth weighted round-robin
algorithm popularised by nginx. On every pick, each item's running score grows
by its weight, the item with the highest score is selected, and the total
weight is subtracted from the selected score. Over one cycle of
``total_weight`` picks each item is selected exactly ``weight`` times, with
heavier items spread through the cycle rather than emitted in one burst.

Ties are broken by declaration order: the item listed first wins. The sequence
therefore depends only on the items, their weights and their order.

Weights must be positive integers. Zero weights are rejected, not skipped, so
that a misconfigured item never silently disappears from the rotation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping


class WeightedRoundRobinPicker:
    """Stateful picker over named items with positive integer weights.

    ``weights`` is a mapping of item name to weight, or an iterable of
    ``(name, weight)`` pairs. A non-``str`` name or a non-``int`` weight
    (including ``bool``) raises ``TypeError``. No items, a duplicate name or a
    weight below 1 raises ``ValueError``.

    Instances are not thread-safe; guard shared use with a lock.
    """

    def __init__(self, weights: Mapping[str, int] | Iterable[tuple[str, int]]) -> None:
        pairs = weights.items() if isinstance(weights, Mapping) else weights
        validated: dict[str, int] = {}
        for name, weight in pairs:
            if not isinstance(name, str):
                raise TypeError(f"item name must be str, not {type(name).__name__}")
            if isinstance(weight, bool) or not isinstance(weight, int):
                raise TypeError(
                    f"weight for {name!r} must be int, not {type(weight).__name__}"
                )
            if weight < 1:
                raise ValueError(f"weight for {name!r} must be positive, got {weight}")
            if name in validated:
                raise ValueError(f"duplicate item name: {name!r}")
            validated[name] = weight
        if not validated:
            raise ValueError("at least one item is required")

        self._weights = validated
        self._total_weight = sum(validated.values())
        self._scores = dict.fromkeys(validated, 0)

    @property
    def total_weight(self) -> int:
        """Sum of all weights, which is also the length of one full cycle."""
        return self._total_weight

    def pick(self) -> str:
        """Select the next item and advance the rotation."""
        for name, weight in self._weights.items():
            self._scores[name] += weight
        # max() returns the first maximal key, giving declaration-order ties.
        selected = max(self._scores, key=self._scores.__getitem__)
        self._scores[selected] -= self._total_weight
        return selected

    def pick_many(self, count: int) -> tuple[str, ...]:
        """Return the next ``count`` selections, advancing the rotation.

        A non-``int`` ``count`` (including ``bool``) raises ``TypeError`` and a
        negative one raises ``ValueError``; neither advances the rotation.
        """
        if isinstance(count, bool) or not isinstance(count, int):
            raise TypeError(f"count must be int, not {type(count).__name__}")
        if count < 0:
            raise ValueError(f"count must not be negative, got {count}")
        return tuple(self.pick() for _ in range(count))

    def reset(self) -> None:
        """Restart the rotation from its initial state."""
        self._scores = dict.fromkeys(self._weights, 0)
