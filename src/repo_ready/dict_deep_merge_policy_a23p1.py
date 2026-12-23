"""Deep-merge nested mappings with an explicit policy for list values.

``deep_merge(base, override, list_policy=...)`` returns a new dict:

* keys only in ``base`` or only in ``override`` are kept as they are;
* when both sides hold a mapping under the same key, the mappings are merged
  recursively;
* when both sides hold a list under the same key, the policy decides:

  - ``replace`` (default): the override list replaces the base list;
  - ``concat``: the override items are appended after the base items;
  - ``unique``: like ``concat``, but repeated items are dropped, keeping the
    first occurrence (equality is used, so unhashable items are supported);

* any other combination (scalar vs. anything, mapping vs. list, ...) is
  resolved in favour of the override value.

Inputs are never mutated: every value in the result is a deep copy, so the
result shares no mutable objects with either input. Keys must be strings at
every level that is merged; the policy must be one of the names above.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any

REPLACE = "replace"
CONCAT = "concat"
UNIQUE = "unique"
LIST_POLICIES: frozenset[str] = frozenset({REPLACE, CONCAT, UNIQUE})
DEFAULT_LIST_POLICY = REPLACE


def deep_merge(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
    *,
    list_policy: str = DEFAULT_LIST_POLICY,
) -> dict[str, Any]:
    """Return a new dict merging ``override`` into ``base``.

    Raises ``TypeError`` when an argument is not a mapping, when a merged
    mapping has a non-string key, or when ``list_policy`` is not a string.
    Raises ``ValueError`` when ``list_policy`` is not a known policy name.
    """
    if not isinstance(list_policy, str):
        raise TypeError(f"list_policy must be a string, not {type(list_policy).__name__}")
    if list_policy not in LIST_POLICIES:
        raise ValueError(
            f"unknown list policy {list_policy!r}; expected one of {sorted(LIST_POLICIES)}"
        )
    for name, value in (("base", base), ("override", override)):
        if not isinstance(value, Mapping):
            raise TypeError(f"{name} must be a mapping, not {type(value).__name__}")
    return _merge_mappings(base, override, list_policy, "")


def _merge_mappings(
    base: Mapping[str, Any],
    override: Mapping[str, Any],
    policy: str,
    path: str,
) -> dict[str, Any]:
    _validate_keys(base, path)
    _validate_keys(override, path)
    result: dict[str, Any] = {key: copy.deepcopy(value) for key, value in base.items()}
    for key, value in override.items():
        if key in base:
            old = base[key]
            if isinstance(old, Mapping) and isinstance(value, Mapping):
                result[key] = _merge_mappings(old, value, policy, f"{path}{key}.")
                continue
            if isinstance(old, list) and isinstance(value, list):
                result[key] = _merge_lists(old, value, policy)
                continue
        result[key] = copy.deepcopy(value)
    return result


def _merge_lists(base: list[Any], override: list[Any], policy: str) -> list[Any]:
    if policy == REPLACE:
        return copy.deepcopy(override)
    combined = copy.deepcopy(base) + copy.deepcopy(override)
    if policy == CONCAT:
        return combined
    unique: list[Any] = []
    for item in combined:
        if item not in unique:
            unique.append(item)
    return unique


def _validate_keys(mapping: Mapping[Any, Any], path: str) -> None:
    for key in mapping:
        if not isinstance(key, str):
            location = path.rstrip(".") or "<root>"
            raise TypeError(f"mapping keys must be strings; got {key!r} at {location}")
