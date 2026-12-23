"""Deep-merge nested mappings with an explicit policy for list values.

``deep_merge(base, override, list_policy=...)`` returns a new dict in which
nested mappings are merged key by key and every other value is taken from
``override`` when both sides define the key. Lists found on both sides are
combined according to ``list_policy``:

- ``"replace"``: the override list replaces the base list (default);
- ``"concat"``: the override items are appended after the base items;
- ``"unique"``: like ``"concat"`` but duplicate items are dropped, keeping the
  first occurrence (equality-based, so unhashable items are supported).

Neither input is mutated: every value placed in the result is a deep copy.
Tuples and other sequences are treated as scalars and replaced wholesale.
Keys keep base order first, followed by new keys from ``override``.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, Literal, get_args

ListPolicy = Literal["replace", "concat", "unique"]

_LIST_POLICIES: tuple[str, ...] = get_args(ListPolicy)


def _validate_policy(list_policy: object) -> ListPolicy:
    if not isinstance(list_policy, str):
        raise TypeError(
            f"list_policy must be a str, not {type(list_policy).__name__}"
        )
    if list_policy not in _LIST_POLICIES:
        raise ValueError(
            f"unknown list_policy {list_policy!r}; "
            f"expected one of {', '.join(_LIST_POLICIES)}"
        )
    return list_policy  # type: ignore[return-value]


def _require_mapping(value: object, name: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a Mapping, not {type(value).__name__}")


def _merge_lists(base: list[Any], override: list[Any], policy: ListPolicy) -> list[Any]:
    if policy == "replace":
        return copy.deepcopy(override)
    combined = copy.deepcopy(base) + copy.deepcopy(override)
    if policy == "concat":
        return combined
    unique: list[Any] = []
    for item in combined:
        if item not in unique:
            unique.append(item)
    return unique


def _merge(
    base: Mapping[Any, Any], override: Mapping[Any, Any], policy: ListPolicy
) -> dict[Any, Any]:
    result: dict[Any, Any] = {key: copy.deepcopy(value) for key, value in base.items()}
    for key, value in override.items():
        current = result.get(key)
        if key in result and isinstance(current, Mapping) and isinstance(value, Mapping):
            result[key] = _merge(current, value, policy)
        elif key in result and isinstance(current, list) and isinstance(value, list):
            result[key] = _merge_lists(current, value, policy)
        else:
            result[key] = copy.deepcopy(value)
    return result


def deep_merge(
    base: Mapping[Any, Any],
    override: Mapping[Any, Any],
    *,
    list_policy: ListPolicy = "replace",
) -> dict[Any, Any]:
    """Return a new dict merging ``override`` into ``base`` without mutating either.

    Raises ``TypeError`` if an input is not a mapping or ``list_policy`` is not a
    string, and ``ValueError`` if ``list_policy`` is not a known policy.
    """
    policy = _validate_policy(list_policy)
    _require_mapping(base, "base")
    _require_mapping(override, "override")
    return _merge(base, override, policy)
