"""Deep-merge nested mappings with an explicit policy for lists.

:func:`deep_merge` combines ``override`` into ``base`` and returns a new
``dict``; neither input is modified and the result shares no mutable
containers with them.  Values under the same key are combined as follows:

- two mappings are merged recursively;
- two lists are combined according to the list policy:

  - ``"replace"``: the override list wins (default);
  - ``"concat"``: base items followed by override items;
  - ``"unique"``: like ``"concat"``, keeping only the first of items that
    compare equal with ``==`` (so ``1``, ``1.0`` and ``True`` are duplicates);

- anything else, including mismatched types, takes the override value.

The list policy applies only where both sides hold a list; a list found on one
side only is copied unchanged.  Lists are combined as whole values, so mappings
inside them are never merged with each other.  Tuples are not treated as lists.

Keys keep the order of ``base``, followed by keys new in ``override`` in their
own order.  Every mapping value in the result, including one nested in lists or
tuples, is a plain ``dict``.  Only the standard library is used.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

__all__ = ["LIST_POLICIES", "deep_merge"]

LIST_POLICIES = ("replace", "concat", "unique")

_CYCLE_MESSAGE = "cannot merge self-referencing containers"


def deep_merge(
    base: Mapping[Any, Any],
    override: Mapping[Any, Any],
    list_policy: str = "replace",
) -> dict[Any, Any]:
    """Return a new ``dict`` with ``override`` deep-merged into ``base``.

    Raises :class:`TypeError` when ``base`` or ``override`` is not a mapping or
    ``list_policy`` is not a string, and :class:`ValueError` when
    ``list_policy`` is not one of :data:`LIST_POLICIES` or the traversal meets
    a self-referencing mapping or list.
    """
    for name, value in (("base", base), ("override", override)):
        if not isinstance(value, Mapping):
            raise TypeError(f"{name} must be a mapping, not {type(value).__name__}")
    if not isinstance(list_policy, str):
        raise TypeError(f"list_policy must be a string, not {type(list_policy).__name__}")
    if list_policy not in LIST_POLICIES:
        expected = ", ".join(LIST_POLICIES)
        raise ValueError(f"unknown list_policy {list_policy!r}; expected one of: {expected}")
    return _merge_mappings(base, override, list_policy, frozenset())


def _merge_mappings(
    base: Mapping[Any, Any],
    override: Mapping[Any, Any],
    list_policy: str,
    active: frozenset[tuple[int, int]],
) -> dict[Any, Any]:
    pair = (id(base), id(override))
    if pair in active:
        raise ValueError(_CYCLE_MESSAGE)
    active = active | {pair}

    merged: dict[Any, Any] = {}
    for key, value in base.items():
        if key not in override:
            merged[key] = _copy(value)
            continue
        other = override[key]
        if isinstance(value, Mapping) and isinstance(other, Mapping):
            merged[key] = _merge_mappings(value, other, list_policy, active)
        elif isinstance(value, list) and isinstance(other, list):
            merged[key] = _merge_lists(value, other, list_policy)
        else:
            merged[key] = _copy(other)
    for key, value in override.items():
        if key not in base:
            merged[key] = _copy(value)
    return merged


def _merge_lists(base: list[Any], override: list[Any], list_policy: str) -> list[Any]:
    if list_policy == "replace":
        return _copy(override)
    combined = _copy(base) + _copy(override)
    if list_policy == "concat":
        return combined
    # Compare by equality rather than hashing so unhashable items work.
    unique: list[Any] = []
    for item in combined:
        if item not in unique:
            unique.append(item)
    return unique


def _copy(value: Any, active: frozenset[int] = frozenset()) -> Any:
    """Deep-copy ``value``, turning any mapping (even read-only) into a ``dict``."""
    if not isinstance(value, (Mapping, list, tuple)):
        return copy.deepcopy(value)
    if id(value) in active:
        raise ValueError(_CYCLE_MESSAGE)
    active = active | {id(value)}
    if isinstance(value, Mapping):
        return {key: _copy(item, active) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy(item, active) for item in value]
    # Seeding the memo with converted items lets ``deepcopy`` rebuild the
    # tuple while keeping its type, including named tuples.
    memo = {id(item): _copy(item, active) for item in value}
    return copy.deepcopy(value, memo)
