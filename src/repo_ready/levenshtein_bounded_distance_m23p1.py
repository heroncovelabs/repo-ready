"""Exact Levenshtein edit distance with an optional max-distance cutoff.

Distances count single-character insertions, deletions and substitutions,
each at cost 1. When ``max_distance`` is given, computation stops as soon as
the distance is known to exceed it and ``None`` is returned instead.
"""

from __future__ import annotations

__all__ = ["levenshtein_distance", "normalized_similarity"]


def _require_str(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _require_max_distance(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(
            f"max_distance must be an int or None, got {type(value).__name__}"
        )
    if value < 0:
        raise ValueError(f"max_distance must be >= 0, got {value}")
    return value


def levenshtein_distance(
    source: str, target: str, *, max_distance: int | None = None
) -> int | None:
    """Return the Levenshtein distance between ``source`` and ``target``.

    If ``max_distance`` is set and the distance exceeds it, return ``None``.
    Raises ``TypeError`` for non-string inputs or a non-integer bound and
    ``ValueError`` for a negative bound.
    """
    source = _require_str("source", source)
    target = _require_str("target", target)
    bound = _require_max_distance(max_distance)

    if source == target:
        return 0
    # Iterate over the longer string so each DP row is as short as possible.
    if len(source) < len(target):
        source, target = target, source
    if bound is not None and len(source) - len(target) > bound:
        return None
    if not target:
        return len(source)

    previous = list(range(len(target) + 1))
    for i, source_char in enumerate(source, start=1):
        current = [i]
        for j, target_char in enumerate(target, start=1):
            substitution = previous[j - 1] + (source_char != target_char)
            current.append(min(previous[j] + 1, current[j - 1] + 1, substitution))
        # Row minima never decrease, so once every cell exceeds the bound
        # the final distance must exceed it too.
        if bound is not None and min(current) > bound:
            return None
        previous = current

    distance = previous[-1]
    if bound is not None and distance > bound:
        return None
    return distance


def normalized_similarity(source: str, target: str) -> float:
    """Return ``1 - distance / max(len(source), len(target))`` in ``[0.0, 1.0]``.

    Two empty strings are identical and score ``1.0``. Raises ``TypeError``
    for non-string inputs.
    """
    source = _require_str("source", source)
    target = _require_str("target", target)
    longest = max(len(source), len(target))
    if longest == 0:
        return 1.0
    distance = levenshtein_distance(source, target)
    assert distance is not None  # no bound was given
    return 1.0 - distance / longest
