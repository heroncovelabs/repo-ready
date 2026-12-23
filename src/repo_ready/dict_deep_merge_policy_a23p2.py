"""Deep-merge nested mappings with an explicit policy for lists.

``deep_merge(base, override, list_policy=...)`` returns a new ``dict`` holding
``base`` overlaid with ``override``:

- where both sides hold a mapping under a key, the two are merged recursively;
- where both sides hold a list under a key, ``list_policy`` decides:

  - ``"replace"`` (default): the override list wins;
  - ``"concat"``: base items followed by override items;
  - ``"unique"``: like ``"concat"``, keeping only the first occurrence of each
    item;

- in every other case, including a type mismatch or an explicit ``None``, the
  override value wins.

The policy only applies when lists collide: a list present on one side only is
copied as it is, duplicates included.  Tuples, sets and other containers are
not merged and follow the override-wins rule.  Lists nested inside list items
are never merged with each other.

Items are duplicates under ``"unique"`` when they have the same type and are
equal, compared recursively through mappings, lists and tuples.  So ``1``,
``1.0`` and ``True`` stay distinct, and unhashable items are supported.

Neither input is mutated and the result shares no mutable state with them:
mappings are returned as plain dicts, lists as plain lists, and other values
are deep-copied.  Keys keep ``base`` order, followed by new ``override`` keys.
Self-referencing mappings or lists are not supported.

Only the standard library is used.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, Literal

__all__ = ["CONCAT", "LIST_POLICIES", "ListPolicy", "REPLACE", "UNIQUE", "deep_merge"]

REPLACE: Literal["replace"] = "replace"
CONCAT: Literal["concat"] = "concat"
UNIQUE: Literal["unique"] = "unique"

ListPolicy = Literal["replace", "concat", "unique"]

LIST_POLICIES = (REPLACE, CONCAT, UNIQUE)


def deep_merge(
    base: Mapping[Any, Any],
    override: Mapping[Any, Any],
    *,
    list_policy: ListPolicy = REPLACE,
) -> dict[Any, Any]:
    """Return a new dict with ``override`` deep-merged onto ``base``.

    Raises :class:`TypeError` when either argument is not a mapping and
    :class:`ValueError` when ``list_policy`` is not one of
    :data:`LIST_POLICIES`.
    """
    if not isinstance(base, Mapping):
        raise TypeError("base must be a mapping")
    if not isinstance(override, Mapping):
        raise TypeError("override must be a mapping")
    if list_policy not in LIST_POLICIES:
        raise ValueError(f"unknown list policy: {list_policy!r}")
    return _merge_mappings(base, override, list_policy)


def _merge_mappings(
    base: Mapping[Any, Any],
    override: Mapping[Any, Any],
    list_policy: ListPolicy,
) -> dict[Any, Any]:
    result: dict[Any, Any] = {}
    for key, value in base.items():
        if key in override:
            result[key] = _merge_values(value, override[key], list_policy)
        else:
            result[key] = _copy(value)
    for key, value in override.items():
        if key not in base:
            result[key] = _copy(value)
    return result


def _merge_values(base: Any, override: Any, list_policy: ListPolicy) -> Any:
    if isinstance(base, Mapping) and isinstance(override, Mapping):
        return _merge_mappings(base, override, list_policy)
    if isinstance(base, list) and isinstance(override, list):
        if list_policy == CONCAT:
            return _copy(base) + _copy(override)
        if list_policy == UNIQUE:
            return _unique(_copy(base) + _copy(override))
    return _copy(override)


def _copy(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy(item) for item in value]
    return copy.deepcopy(value)


def _unique(items: list[Any]) -> list[Any]:
    kept: list[Any] = []
    for item in items:
        if not any(_same(item, seen) for seen in kept):
            kept.append(item)
    return kept


def _same(left: Any, right: Any) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(
            _same(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(map(_same, left, right))
    return left is right or bool(left == right)
