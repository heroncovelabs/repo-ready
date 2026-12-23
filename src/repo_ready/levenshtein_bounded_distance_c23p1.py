"""Exact Levenshtein edit distance with an optional early cutoff.

:func:`levenshtein_distance` counts the minimum number of single-character
insertions, deletions and substitutions that turn one string into another.
When ``max_distance`` is given the computation stops as soon as the distance
is known to exceed it and returns ``None`` instead, which keeps "is this close
enough?" checks cheap on long, dissimilar inputs.

:func:`levenshtein_similarity` normalizes the distance into ``[0.0, 1.0]`` as
``1 - distance / max(len(a), len(b))``; two empty strings are identical and
score ``1.0``.
"""

from __future__ import annotations


class LevenshteinError(ValueError):
    """Raised when an argument is not a valid Levenshtein input."""


def _check_text(name: str, value: object) -> str:
    if not isinstance(value, str):
        raise LevenshteinError(f"{name} must be a str, got {type(value).__name__}")
    return value


def _check_max_distance(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise LevenshteinError(
            f"max_distance must be an int or None, got {type(value).__name__}"
        )
    if value < 0:
        raise LevenshteinError(f"max_distance must be >= 0, got {value}")
    return value


def levenshtein_distance(a: str, b: str, max_distance: int | None = None) -> int | None:
    """Return the edit distance between ``a`` and ``b``.

    If ``max_distance`` is given and the distance is greater than it, return
    ``None`` without finishing the full computation.
    """
    a = _check_text("a", a)
    b = _check_text("b", b)
    limit = _check_max_distance(max_distance)

    # Shared prefixes and suffixes never contribute edits.
    start = 0
    while start < len(a) and start < len(b) and a[start] == b[start]:
        start += 1
    end_a, end_b = len(a), len(b)
    while end_a > start and end_b > start and a[end_a - 1] == b[end_b - 1]:
        end_a -= 1
        end_b -= 1
    a, b = a[start:end_a], b[start:end_b]

    # Iterate over the longer string so each row is as short as possible.
    if len(a) < len(b):
        a, b = b, a
    if limit is not None and len(a) - len(b) > limit:
        return None
    if not b:
        return len(a)

    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, start=1):
        current = [i]
        for j, char_b in enumerate(b, start=1):
            substitution = previous[j - 1] + (char_a != char_b)
            current.append(min(previous[j] + 1, current[j - 1] + 1, substitution))
        # The smallest value in a row never decreases further down the table,
        # so once the whole row is past the limit the final distance is too.
        if limit is not None and min(current) > limit:
            return None
        previous = current

    distance = previous[-1]
    if limit is not None and distance > limit:
        return None
    return distance


def levenshtein_similarity(a: str, b: str) -> float:
    """Return ``1 - distance / max(len(a), len(b))``, in ``[0.0, 1.0]``."""
    a = _check_text("a", a)
    b = _check_text("b", b)
    longest = max(len(a), len(b))
    if longest == 0:
        return 1.0
    distance = levenshtein_distance(a, b)
    assert distance is not None
    return 1.0 - distance / longest
